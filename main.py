"""Aplicacao Streamlit para demonstracao do trabalho."""

from __future__ import annotations

from typing import Any

try:
    import streamlit as st
except ModuleNotFoundError:  # pragma: no cover - o ambiente de testes nao tem Streamlit
    st = None

from algoritmos import (
    ResultadoProcura,
    a_estrela,
    custo_uniforme,
    profundidade_limitada,
    procura_sofrega,
)
from dados import CIDADES, FARO, GRAFO, HEURISTICA_FARO
from geocoding import construir_geojson_caminho, construir_heuristica_por_destino
from llm import obter_atracoes, verificar_disponibilidade_ollama
from ocr import ler_matricula_de_upload, obter_status_motor_ocr

DESTINO_DEMONSTRACAO = FARO
ALGORITMOS_DISPONIVEIS = (
    "Custo Uniforme",
    "Profundidade Limitada",
    "Procura Sôfrega",
    "A*",
)


def executar_procura(
    algoritmo: str,
    origem: str,
    destino: str = DESTINO_DEMONSTRACAO,
    limite: int | None = None,
) -> ResultadoProcura:
    if algoritmo == "Custo Uniforme":
        return custo_uniforme(GRAFO, origem, destino)
    if algoritmo == "Profundidade Limitada":
        if limite is None:
            raise ValueError("O algoritmo de profundidade limitada exige um limite.")
        return profundidade_limitada(GRAFO, origem, destino, limite)

    heuristica = HEURISTICA_FARO
    if destino != FARO:
        try:
            heuristica = construir_heuristica_por_destino(CIDADES, destino)
        except ValueError as exc:
            raise ValueError(
                f"Nao foi possivel calcular heuristica por geocoding para o destino '{destino}': {exc}"
            ) from exc

    if algoritmo == "Procura Sôfrega":
        return procura_sofrega(GRAFO, heuristica, origem, destino)
    if algoritmo == "A*":
        return a_estrela(GRAFO, heuristica, origem, destino)

    raise ValueError(f"Algoritmo desconhecido: {algoritmo}")


def _resultado_para_tabela(resultado: ResultadoProcura) -> list[dict[str, Any]]:
    tabela: list[dict[str, Any]] = []
    for iteracao in resultado["iteracoes"]:
        itens_fronteira: list[str] = []
        for estado in iteracao["fronteira"]:
            prioridade = estado["prioridade"]
            heuristica = estado["heuristica"]
            if prioridade is not None:
                itens_fronteira.append(
                    f"{estado['no']} (f={prioridade}, g={estado['custo']}, h={heuristica})"
                )
            else:
                itens_fronteira.append(f"{estado['no']} (g={estado['custo']})")

        tabela.append(
            {
                "Iteracao": iteracao["indice"],
                "No Expandido": iteracao["no_expandido"],
                "Caminho": " -> ".join(iteracao["caminho_expandido"]),
                "Custo": iteracao["custo_acumulado"],
                "Profundidade": iteracao["profundidade"],
                "Prioridade": iteracao["prioridade_expandida"],
                "Heuristica": iteracao["heuristica_expandida"],
                "Fronteira": " | ".join(itens_fronteira),
            }
        )
    return tabela


def render_app() -> None:
    if st is None:
        raise RuntimeError(
            "Streamlit nao esta instalado. Instale as dependencias e execute "
            "`streamlit run main.py`."
        )

    import os
    import pydeck as pdk

    st.set_page_config(page_title="Painel de Frota Turistica", layout="wide")

    mapbox_token = None
    if hasattr(st, "secrets"):
        mapbox_token = st.secrets.get("MAPBOX_API_KEY")
    mapbox_token = mapbox_token or os.environ.get("MAPBOX_API_KEY")
    st.title("Painel de Frota Turistica")
    st.caption(
        "Login por OCR da matricula, procura de rotas para Faro e resumo "
        "turistico com LLM local."
    )

    ocr_disponivel, ocr_erro = obter_status_motor_ocr()
    ollama_disponivel, ollama_erro = verificar_disponibilidade_ollama(timeout=0.5)

    if not ocr_disponivel:
        st.warning(f"OCR indisponivel neste ambiente: {ocr_erro}")
    if not ollama_disponivel:
        st.warning(f"LLM local indisponivel neste ambiente: {ollama_erro}")

    if "matricula_autenticada" not in st.session_state:
        st.session_state.matricula_autenticada = None

    if st.session_state.matricula_autenticada is None:
        st.subheader("Login por OCR — Matricula do Veiculo")
        imagem = st.file_uploader(
            "Faz upload de uma imagem com a matricula do veiculo",
            type=["png", "jpg", "jpeg"],
        )

        if imagem is not None:
            resultado_ocr = ler_matricula_de_upload(imagem.getvalue())
            if resultado_ocr["texto_bruto"]:
                st.write(f"Texto OCR: `{resultado_ocr['texto_bruto']}`")
            if resultado_ocr["valida"]:
                st.session_state.matricula_autenticada = resultado_ocr[
                    "matricula_normalizada"
                ]
                st.rerun()
            else:
                st.error(
                    resultado_ocr["erro"] or "Nao foi possivel validar a matricula."
                )

        return

    st.success(
        f"Sessao iniciada com a matricula `{st.session_state.matricula_autenticada}`"
    )
    if st.button("Terminar sessao"):
        st.session_state.matricula_autenticada = None
        st.rerun()

    st.subheader("Procura de Rotas")
    col_origem, col_destino, col_algoritmo = st.columns(3)

    with col_origem:
        origem = st.selectbox("Cidade de origem", CIDADES, index=0)
    with col_destino:
        destino = st.selectbox(
            "Destino",
            CIDADES,
            index=CIDADES.index(DESTINO_DEMONSTRACAO),
            help=(
                "Para Faro usa-se a heuristica fixa (Tabela 2). Para outros destinos, "
                "a heuristica e calculada com base em coordenadas (lat/lon) e distancia "
                "em linha reta."
            ),
        )
    with col_algoritmo:
        algoritmo = st.selectbox("Algoritmo", ALGORITMOS_DISPONIVEIS)

    limite = None
    if algoritmo == "Profundidade Limitada":
        limite = int(
            st.number_input(
                "Limite de profundidade",
                min_value=0,
                value=3,
                step=1,
            )
        )

    if st.button("Calcular percurso", type="primary"):
        try:
            resultado = executar_procura(algoritmo, origem, destino, limite)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.write(
            f"Algoritmo executado: `{resultado['algoritmo']}` | "
            f"Iteracoes: `{resultado['total_iteracoes']}`"
        )

        if resultado["encontrado"]:
            st.success(
                f"Matricula: `{st.session_state.matricula_autenticada}` | "
                "Caminho encontrado: "
                + " -> ".join(resultado["caminho_final"])
            )
            st.metric("Distancia Total", f"{resultado['distancia_total']} km")
        else:
            st.error(resultado["motivo_falha"] or "Nao foi possivel encontrar um caminho.")

        if resultado["encontrado"]:
            geojson, sem_coords, pontos = construir_geojson_caminho(resultado["caminho_final"])
            if sem_coords:
                st.warning(
                    "Nao foi possivel obter coordenadas para: " + ", ".join(sem_coords)
                )

            if pontos:
                lats = [lat for _, lat, _ in pontos]
                lons = [lon for _, _, lon in pontos]
                center_lat = sum(lats) / len(lats)
                center_lon = sum(lons) / len(lons)

                if mapbox_token is None:
                    st.warning(
                        "MAPBOX_API_KEY nao configurada. O mapa base pode ficar em branco. "
                        "Defina MAPBOX_API_KEY no ambiente ou em st.secrets."
                    )

                view_state = pdk.ViewState(
                    latitude=center_lat,
                    longitude=center_lon,
                    zoom=6,
                )

                features = geojson.get("features", [])
                geojson_pontos = {
                    "type": "FeatureCollection",
                    "features": [
                        feature for feature in features if feature.get("geometry", {}).get("type") == "Point"
                    ],
                }
                geojson_linha = {
                    "type": "FeatureCollection",
                    "features": [
                        feature
                        for feature in features
                        if feature.get("geometry", {}).get("type") == "LineString"
                    ],
                }

                line_layer = pdk.Layer(
                    "GeoJsonLayer",
                    geojson_linha,
                    stroked=True,
                    filled=False,
                    get_line_color="[220, 53, 69, 220]",
                    get_line_width=4,
                    line_width_min_pixels=2,
                    pickable=False,
                )
                point_layer = pdk.Layer(
                    "GeoJsonLayer",
                    geojson_pontos,
                    stroked=False,
                    filled=True,
                    get_fill_color="[0, 122, 255, 200]",
                    point_radius_min_pixels=6,
                    pickable=True,
                )

                deck = pdk.Deck(
                    initial_view_state=view_state,
                    layers=[line_layer, point_layer],
                    map_style="mapbox://styles/mapbox/light-v10",
                    api_keys={"mapbox": mapbox_token} if mapbox_token else None,
                    tooltip=True,
                )

                st.subheader("Mapa do percurso")
                st.pydeck_chart(deck, use_container_width=True)
            else:
                st.info(
                    "Percurso encontrado, mas nao foi possivel apresentar o mapa "
                    "(sem coordenadas suficientes)."
                )

        if resultado["encontrado"]:
            st.subheader("Atracoes Turisticas")
            if not ollama_disponivel:
                st.info(
                    "O percurso foi calculado, mas o Ollama nao esta disponivel "
                    "para gerar as atracoes turisticas."
                )
            else:
                for cidade in resultado["caminho_final"]:
                    resposta = obter_atracoes(cidade)
                    if resposta["disponivel"]:
                        st.markdown(f"**{cidade}**")
                        for atracao in resposta["atracoes"]:
                            st.write(f"- {atracao}")
                    else:
                        st.info(f"{cidade}: {resposta['erro']}")


if __name__ == "__main__":
    if st is None:
        print(
            "Streamlit nao esta instalado. Instale as dependencias e execute "
            "`streamlit run main.py`."
        )
    else:
        render_app()
