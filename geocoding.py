"""Geocoding e heurística por distância em linha reta.

- Para Faro, a aplicação usa heurística fixa (Tabela 2) definida em `dados.py`.
- Para outros destinos, calculamos heurísticas com base em coordenadas (lat/lon)
  obtidas via Nominatim (OpenStreetMap) e distância Haversine.

O código é desenhado para permitir testes offline via injeção de `geocoder`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Callable, Iterable

from dados import COORDENADAS_CIDADES
from urllib import error, parse, request

_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_USER_AGENT = "AI-Project-OCR/1.0 (educational project; contact: local)"

_CACHE_COORDS: dict[str, tuple[float, float]] = {}
_CACHE_ERROR: dict[str, ValueError] = {}


def geocodificar_cidade_osm(cidade: str, timeout: float = 2.0) -> tuple[float, float]:
    cidade = cidade.strip()
    if not cidade:
        raise ValueError("A cidade nao pode ser vazia.")

    coords = _CACHE_COORDS.get(cidade)
    if coords is not None:
        return coords

    cached_error = _CACHE_ERROR.get(cidade)
    if cached_error is not None:
        raise cached_error

    query = {
        "q": f"{cidade}, Portugal",
        "format": "json",
        "limit": "1",
    }
    url = f"{_NOMINATIM_URL}?{parse.urlencode(query)}"
    pedido = request.Request(url, headers={"User-Agent": _USER_AGENT}, method="GET")

    try:
        with request.urlopen(pedido, timeout=timeout) as resposta:
            corpo = resposta.read().decode("utf-8")
    except error.HTTPError as exc:
        if exc.code == 429:
            erro_429 = ValueError(
                "Nao foi possivel contactar o geocoding (Nominatim): Too many requests. "
                "Aguarde alguns segundos e tente novamente."
            )
            _CACHE_ERROR[cidade] = erro_429
            raise erro_429 from exc
        raise ValueError(
            f"Nao foi possivel contactar o geocoding (Nominatim): HTTP {exc.code}"
        ) from exc
    except error.URLError as exc:
        raise ValueError(f"Nao foi possivel contactar o geocoding (Nominatim): {exc.reason}") from exc
    except TimeoutError as exc:
        raise ValueError("Timeout ao contactar o geocoding (Nominatim).") from exc

    try:
        dados = json.loads(corpo)
    except json.JSONDecodeError as exc:
        raise ValueError("Resposta invalida do geocoding (JSON mal formado).") from exc

    if not isinstance(dados, list) or not dados:
        raise ValueError(f"Geocoding sem resultados para: {cidade}")

    item = dados[0]
    lat = item.get("lat")
    lon = item.get("lon")
    if not isinstance(lat, str) or not isinstance(lon, str):
        raise ValueError("Resposta do geocoding sem campos 'lat'/'lon'.")

    try:
        coords = (float(lat), float(lon))
    except ValueError as exc:
        raise ValueError("Resposta do geocoding com lat/lon invalidos.") from exc

    _CACHE_COORDS[cidade] = coords
    return coords


def distancia_haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1 = a
    lat2, lon2 = b

    # Raio médio da Terra em km.
    r = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    h = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(h), math.sqrt(1 - h))
    return r * c


def obter_coordenadas_cidade(
    cidade: str,
    geocoder: Callable[[str], tuple[float, float]] = geocodificar_cidade_osm,
    coordenadas_fixas: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[float, float]:
    """Resolve coordenadas de uma cidade usando coordenadas fixas como 1a opcao."""

    cidade = cidade.strip()
    if not cidade:
        raise ValueError("A cidade nao pode ser vazia.")

    if coordenadas_fixas is None:
        coordenadas_fixas = COORDENADAS_CIDADES

    coords = coordenadas_fixas.get(cidade)
    if coords is not None:
        return coords

    return geocoder(cidade)


def construir_geojson_caminho(
    caminho: Iterable[str],
    resolver: Callable[[str], tuple[float, float]] = obter_coordenadas_cidade,
) -> tuple[dict, tuple[str, ...], tuple[tuple[str, float, float], ...]]:
    """Cria um FeatureCollection GeoJSON (points + LineString) para um caminho.

    Devolve (geojson, cidades_sem_coords, pontos).
    """

    pontos: list[tuple[str, float, float]] = []
    sem_coords: list[str] = []

    for cidade in dict.fromkeys(caminho):
        try:
            lat, lon = resolver(cidade)
        except ValueError:
            sem_coords.append(cidade)
            continue

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            sem_coords.append(cidade)
            continue

        pontos.append((cidade, lat, lon))

    features: list[dict] = []
    for ordem, (cidade, lat, lon) in enumerate(pontos, start=1):
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {"cidade": cidade, "ordem": ordem},
            }
        )

    if len(pontos) >= 2:
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, lat] for _, lat, lon in pontos],
                },
                "properties": {"tipo": "percurso"},
            }
        )

    return {"type": "FeatureCollection", "features": features}, tuple(sem_coords), tuple(pontos)


def construir_heuristica_por_destino(
    cidades: Iterable[str],
    destino: str,
    geocoder: Callable[[str], tuple[float, float]] = geocodificar_cidade_osm,
    coordenadas_fixas: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, int]:
    destino = destino.strip()
    if not destino:
        raise ValueError("O destino nao pode ser vazio.")

    destino_coords = obter_coordenadas_cidade(
        destino,
        geocoder=geocoder,
        coordenadas_fixas=coordenadas_fixas,
    )
    heuristica: dict[str, int] = {}

    for cidade in cidades:
        coords = obter_coordenadas_cidade(
            cidade,
            geocoder=geocoder,
            coordenadas_fixas=coordenadas_fixas,
        )
        dist = distancia_haversine_km(coords, destino_coords)
        heuristica[cidade] = int(round(dist))

    heuristica[destino] = 0
    return heuristica


__all__ = [
    "construir_geojson_caminho",
    "construir_heuristica_por_destino",
    "distancia_haversine_km",
    "geocodificar_cidade_osm",
    "obter_coordenadas_cidade",
]
