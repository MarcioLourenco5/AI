import importlib
import unittest

from dados import FARO


class MainTests(unittest.TestCase):
    def test_main_e_importavel_e_expoe_o_fluxo_principal(self) -> None:
        main = importlib.import_module("main")

        self.assertTrue(callable(main.render_app))
        self.assertEqual(main.DESTINO_DEMONSTRACAO, FARO)
        self.assertIn("Custo Uniforme", main.ALGORITMOS_DISPONIVEIS)

        resultado = main.executar_procura("Custo Uniforme", "Coimbra")
        self.assertTrue(resultado["encontrado"])
        self.assertEqual(resultado["objetivo"], FARO)

    def test_executar_procura_suporta_destino_diferente_de_faro_sem_rede(self) -> None:
        main = importlib.import_module("main")

        def geocoder_falso(cidade: str):
            mapa = {
                "Coimbra": (40.2033, -8.4103),
                "Porto": (41.1579, -8.6291),
            }
            # fallback deterministic for remaining cidades
            if cidade not in mapa:
                return (40.0, -8.0)
            return mapa[cidade]

        import geocoding

        # Pylance pode reclamar de assign em atributo de modulo; em runtime e valido.
        heuristica_original = main.construir_heuristica_por_destino  # type: ignore[attr-defined]
        try:
            main.construir_heuristica_por_destino = (  # type: ignore[attr-defined]
                lambda cidades, destino: geocoding.construir_heuristica_por_destino(
                    cidades, destino, geocoder=geocoder_falso
                )
            )

            resultado = main.executar_procura("A*", "Coimbra", "Porto")
        finally:
            main.construir_heuristica_por_destino = heuristica_original  # type: ignore[attr-defined]
        self.assertTrue(resultado["encontrado"])
        self.assertEqual(resultado["objetivo"], "Porto")
        self.assertEqual(resultado["caminho_final"][0], "Coimbra")
        self.assertEqual(resultado["caminho_final"][-1], "Porto")


if __name__ == "__main__":
    unittest.main()
