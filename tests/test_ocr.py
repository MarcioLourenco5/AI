import unittest
from unittest.mock import patch

import ocr


class FakeEasyOCR:
    class Reader:
        def __init__(self, languages, gpu=False):
            self.languages = languages
            self.gpu = gpu

        def readtext(self, path, detail=0, paragraph=False):
            return ["aa 00 aa"]


class FakeEasyOCRFatura:
    class Reader:
        def __init__(self, languages, gpu=False):
            self.languages = languages
            self.gpu = gpu

        def readtext(self, path, detail=0, paragraph=False):
            return ["Fatura 2024 NIF 123456789 Matricula AB-12-CD Total 19,99"]


class FakeEasyOCRMultiplas:
    class Reader:
        def __init__(self, languages, gpu=False):
            self.languages = languages
            self.gpu = gpu

        def readtext(self, path, detail=0, paragraph=False):
            return ["AB_12_CD ... e depois AB-12-CD"]


class FakeEasyOCRDE2020:
    class Reader:
        def __init__(self, languages, gpu=False):
            self.languages = languages
            self.gpu = gpu

        def readtext(self, path, detail=0, paragraph=False):
            return ["Texto irrelevante DE 2020 mais texto"]


class FakeEasyOCRRuidoDuplicado:
    class Reader:
        def __init__(self, languages, gpu=False):
            self.languages = languages
            self.gpu = gpu

        def readtext(self, path, detail=0, paragraph=False):
            return ["12 12 E AA E 07 07 P"]


class OCRTests(unittest.TestCase):
    def setUp(self) -> None:
        ocr.limpar_cache_easyocr()
        ocr.limpar_cache_yolo()

    def test_valida_os_quatro_formatos_classicos(self) -> None:
        matriculas = ("AA-00-AA", "00-AA-00", "00-00-AA", "AA-00-00")

        for matricula in matriculas:
            with self.subTest(matricula=matricula):
                self.assertTrue(ocr.validar_matricula(matricula))
                self.assertEqual(ocr.normalizar_matricula(matricula), matricula)

    def test_normaliza_ruido_tipico_de_ocr(self) -> None:
        self.assertEqual(ocr.normalizar_matricula(" aa 00 aa "), "AA-00-AA")
        self.assertEqual(ocr.normalizar_matricula("12ab34"), "12-AB-34")
        self.assertEqual(ocr.normalizar_matricula("ab0000"), "AB-00-00")

    def test_rejeita_textos_invalidos(self) -> None:
        invalidos = ("", "ABC1234", "WXYZJK", "12CDXY", "###")

        for texto in invalidos:
            with self.subTest(texto=texto):
                self.assertFalse(ocr.validar_matricula(texto))
                self.assertIsNone(ocr.normalizar_matricula(texto))

    def test_ler_matricula_de_upload_faz_fallback_quando_easyocr_falta(self) -> None:
        with patch(
            "ocr._carregar_easyocr",
            side_effect=ModuleNotFoundError("EasyOCR nao esta instalado."),
        ):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertFalse(resultado["valida"])
        self.assertIsNone(resultado["matricula_normalizada"])
        self.assertEqual(resultado["motor"], "easyocr")
        self.assertIn("EasyOCR", resultado["erro"] or "")

    def test_ler_matricula_de_upload_normaliza_resultado_quando_ocr_funciona(self) -> None:
        with patch("ocr._carregar_easyocr", return_value=FakeEasyOCR):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertTrue(resultado["valida"])
        self.assertEqual(resultado["matricula_normalizada"], "AA-00-AA")
        self.assertEqual(resultado["texto_bruto"], "aa 00 aa")
        self.assertIsNone(resultado["erro"])

    def test_ler_matricula_de_upload_usa_recorte_quando_yolo_deteta(self) -> None:
        class FakeBoxes:
            conf = type("T", (), {"tolist": lambda self: [0.9]})()
            xyxy = type("T", (), {"tolist": lambda self: [[0.1, 0.1, 0.9, 0.9]]})()

        class FakeResult:
            boxes = FakeBoxes()

        class FakeModel:
            def predict(self, imagem, verbose=False):
                return [FakeResult()]

        class FakeYOLO:
            def __init__(self, pesos):
                self.pesos = pesos

            def predict(self, imagem, verbose=False):
                return [FakeResult()]

        # precisa de bytes que sejam uma imagem válida para o Pillow abrir
        imagem_minima = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc````\x00\x00\x00\x05\x00\x01"
            b"\x0d\n\x2d\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        def fake_extrair(imagem_bytes: bytes) -> list[str]:
            # Se veio YOLO, deve ser um PNG e não o input original.
            self.assertNotEqual(imagem_bytes, imagem_minima)
            self.assertTrue(imagem_bytes.startswith(b"\x89PNG"))
            return ["aa 00 aa"]

        with (
            patch("ocr._carregar_easyocr", return_value=FakeEasyOCR),
            patch("ocr._carregar_yolo", return_value=FakeYOLO),
            patch("ocr._recortar_matricula_com_yolo", return_value=b"\x89PNGfake"),
            patch("ocr._extrair_texto_com_easyocr", side_effect=fake_extrair),
        ):
            resultado = ocr.ler_matricula_de_upload(imagem_minima)

        self.assertTrue(resultado["valida"])
        self.assertEqual(resultado["matricula_normalizada"], "AA-00-AA")
        self.assertEqual(resultado["motor"], "easyocr+yolo")

    def test_ler_matricula_de_upload_encontra_matricula_no_meio_de_texto(self) -> None:
        with patch("ocr._carregar_easyocr", return_value=FakeEasyOCRFatura):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertTrue(resultado["valida"])
        self.assertEqual(resultado["matricula_normalizada"], "AB-12-CD")

    def test_ler_matricula_de_upload_prefere_separador_classico(self) -> None:
        with patch("ocr._carregar_easyocr", return_value=FakeEasyOCRMultiplas):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertTrue(resultado["valida"])
        self.assertEqual(resultado["matricula_normalizada"], "AB-12-CD")

    def test_ler_matricula_de_upload_nao_valida_de_2020(self) -> None:
        with patch("ocr._carregar_easyocr", return_value=FakeEasyOCRDE2020):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertFalse(resultado["valida"])
        self.assertIsNone(resultado["matricula_normalizada"])

    def test_ler_matricula_de_upload_recupera_de_ruido_duplicado(self) -> None:
        with patch("ocr._carregar_easyocr", return_value=FakeEasyOCRRuidoDuplicado):
            resultado = ocr.ler_matricula_de_upload(b"imagem")

        self.assertTrue(resultado["valida"])
        self.assertEqual(resultado["matricula_normalizada"], "12-AA-07")


if __name__ == "__main__":
    unittest.main()
