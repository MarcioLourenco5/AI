import unittest

import geocoding
from dados import CIDADES, FARO


class GeocodingTests(unittest.TestCase):
    def test_obter_coordenadas_cidade_prefere_coordenadas_fixas(self) -> None:
        chamadas: list[str] = []

        def geocoder_falso(cidade: str):
            chamadas.append(cidade)
            return (0.0, 0.0)

        coords = geocoding.obter_coordenadas_cidade(
            FARO, geocoder=geocoder_falso, coordenadas_fixas={FARO: (1.0, 2.0)}
        )
        self.assertEqual(coords, (1.0, 2.0))
        self.assertEqual(chamadas, [])

    def test_construir_geojson_caminho_cria_point_e_linha(self) -> None:
        def resolver(cidade: str):
            mapa = {
                "Coimbra": (40.2033, -8.4103),
                "Porto": (41.1579, -8.6291),
            }
            if cidade not in mapa:
                raise ValueError("sem coords")
            return mapa[cidade]

        geojson, sem_coords, pontos = geocoding.construir_geojson_caminho(
            ["Coimbra", "Porto"], resolver=resolver
        )
        self.assertEqual(sem_coords, ())
        self.assertEqual(geojson["type"], "FeatureCollection")
        features = geojson["features"]
        tipos = [f["geometry"]["type"] for f in features]
        self.assertIn("Point", tipos)
        self.assertIn("LineString", tipos)

        for _cidade, lat, lon in pontos:
            self.assertTrue(-90.0 <= lat <= 90.0)
            self.assertTrue(-180.0 <= lon <= 180.0)

    def test_distancia_haversine_zero_para_pontos_iguais(self) -> None:
        self.assertAlmostEqual(
            geocoding.distancia_haversine_km((40.0, -8.0), (40.0, -8.0)),
            0.0,
            places=6,
        )

    def test_construir_heuristica_por_destino_com_geocoder_mock(self) -> None:
        def geocoder_falso(cidade: str):
            # Coordenadas arbitrarias, mas deterministicas.
            base = (40.0, -8.0)
            if cidade == FARO:
                return (37.0194, -7.9304)
            if cidade == "Porto":
                return (41.1579, -8.6291)
            if cidade == "Coimbra":
                return (40.2033, -8.4103)
            return base

        heuristica = geocoding.construir_heuristica_por_destino(
            CIDADES, "Porto", geocoder=geocoder_falso
        )

        self.assertEqual(set(heuristica.keys()), set(CIDADES))
        self.assertEqual(heuristica["Porto"], 0)
        self.assertTrue(all(isinstance(v, int) and v >= 0 for v in heuristica.values()))


if __name__ == "__main__":
    unittest.main()
