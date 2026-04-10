import unittest

import geocoding
from dados import CIDADES, FARO


class GeocodingTests(unittest.TestCase):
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
