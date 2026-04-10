"""Utilitarios de OCR para leitura de matriculas por upload."""

from __future__ import annotations

import io
import os
import re
import tempfile
from functools import lru_cache
from types import ModuleType
from typing import Any, TypedDict

FORMAS_MATRICULA = ("LLDDLL", "DDLLDD", "DDDDLL", "LLDDDD")
MAPA_LETRAS = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
}
MAPA_DIGITOS = {
    "A": "4",
    "B": "8",
    "D": "0",
    "G": "6",
    "I": "1",
    "L": "1",
    "O": "0",
    "Q": "0",
    "S": "5",
    "T": "1",
    "U": "0",
    "Z": "2",
}


class ResultadoOCR(TypedDict):
    texto_bruto: str
    matricula_normalizada: str | None
    valida: bool
    motor: str
    erro: str | None


class ResultadoOCRComRecorte(ResultadoOCR, total=False):
    imagem_recortada: bytes


def _carregar_easyocr() -> ModuleType:
    try:
        import easyocr
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "EasyOCR nao esta instalado. Instale as dependencias para ativar o OCR."
        ) from exc

    return easyocr


def _carregar_yolo() -> Any:
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Ultralytics/YOLO nao esta instalado. Instale 'ultralytics' para ativar o detetor."
        ) from exc

    return YOLO


def obter_status_motor_ocr() -> tuple[bool, str | None]:
    try:
        _carregar_easyocr()
    except ModuleNotFoundError as exc:
        return False, str(exc)

    return True, None


def obter_status_detector_matricula() -> tuple[bool, str | None]:
    try:
        _carregar_yolo()
    except ModuleNotFoundError as exc:
        return False, str(exc)

    return True, None


def obter_leitor_easyocr() -> Any:
    easyocr = _carregar_easyocr()
    return easyocr.Reader(["en"], gpu=False)


def limpar_cache_easyocr() -> None:
    return


@lru_cache(maxsize=4)
def obter_modelo_yolo(pesos: str) -> Any:
    # Cache per `pesos`, but still respect test patches of _carregar_yolo.
    YOLO = _carregar_yolo()
    return YOLO(pesos)


def limpar_cache_yolo() -> None:
    obter_modelo_yolo.cache_clear()


def _limpar_texto(texto: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", texto.upper())


def _normalizar_caractere(caractere: str, tipo: str) -> tuple[str | None, int]:
    if tipo == "L":
        normalizado = MAPA_LETRAS.get(caractere, caractere)
        if not normalizado.isalpha():
            return None, 0
        return normalizado, int(normalizado != caractere)

    normalizado = MAPA_DIGITOS.get(caractere, caractere)
    if not normalizado.isdigit():
        return None, 0
    return normalizado, int(normalizado != caractere)


def _formatar_matricula(caracteres: str) -> str:
    return f"{caracteres[:2]}-{caracteres[2:4]}-{caracteres[4:6]}"


def normalizar_matricula(texto: str) -> str | None:
    texto_limpo = _limpar_texto(texto)
    if len(texto_limpo) != 6:
        return None

    candidatos: list[tuple[int, int, str]] = []

    for ordem, padrao in enumerate(FORMAS_MATRICULA):
        caracteres_normalizados: list[str] = []
        substituicoes = 0

        for caractere, tipo in zip(texto_limpo, padrao, strict=True):
            normalizado, custo = _normalizar_caractere(caractere, tipo)
            if normalizado is None:
                break
            caracteres_normalizados.append(normalizado)
            substituicoes += custo
        else:
            candidatos.append(
                (substituicoes, ordem, _formatar_matricula("".join(caracteres_normalizados)))
            )

    if not candidatos:
        return None

    _, _, matricula = min(candidatos)
    return matricula


def validar_matricula(texto: str) -> bool:
    return normalizar_matricula(texto) is not None


def _extrair_texto_com_easyocr(imagem_bytes: bytes) -> list[str]:
    caminho_temporario = ""

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as ficheiro:
            ficheiro.write(imagem_bytes)
            caminho_temporario = ficheiro.name

        leitor = obter_leitor_easyocr()
        texto_extraido = leitor.readtext(
            caminho_temporario,
            detail=0,
            paragraph=False,
        )
        return [str(item) for item in texto_extraido]
    finally:
        if caminho_temporario and os.path.exists(caminho_temporario):
            os.remove(caminho_temporario)


def _recortar_matricula_com_yolo(
    imagem_bytes: bytes,
    *,
    pesos: str = "keremberke/yolov8n-license-plate",
    margem: float = 0.15,
) -> bytes | None:
    """Tenta detetar e recortar a matrícula.

    Retorna o recorte (PNG) ou None se não houver deteção/YOLO indisponível.
    """

    from PIL import Image

    imagem = Image.open(io.BytesIO(imagem_bytes)).convert("RGB")
    modelo = obter_modelo_yolo(pesos)

    resultados = modelo.predict(imagem, verbose=False)
    if not resultados:
        return None

    resultado = resultados[0]
    caixas = getattr(resultado, "boxes", None)
    if caixas is None:
        return None

    melhor: tuple[float, float, tuple[float, float, float, float]] | None = None

    confs = getattr(caixas, "conf", None)
    xys = getattr(caixas, "xyxy", None)
    if confs is None or xys is None:
        return None

    conf_list = confs.tolist()
    xyxy_list = xys.tolist()

    for conf, xyxy in zip(conf_list, xyxy_list, strict=False):
        x1, y1, x2, y2 = (float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3]))
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = (float(conf), area)
        if melhor is None or score > (melhor[0], melhor[1]):
            melhor = (score[0], score[1], (x1, y1, x2, y2))

    if melhor is None:
        return None

    _, _, (x1, y1, x2, y2) = melhor

    largura, altura = imagem.size
    dx = (x2 - x1) * margem
    dy = (y2 - y1) * margem

    x1n = max(0, int(x1 - dx))
    y1n = max(0, int(y1 - dy))
    x2n = min(largura, int(x2 + dx))
    y2n = min(altura, int(y2 + dy))

    if x2n <= x1n or y2n <= y1n:
        return None

    recorte = imagem.crop((x1n, y1n, x2n, y2n))

    from PIL import ImageEnhance

    recorte = recorte.convert("L")
    recorte = ImageEnhance.Contrast(recorte).enhance(2.0)

    buffer = io.BytesIO()
    recorte.save(buffer, format="PNG")
    return buffer.getvalue()


def ler_matricula_de_upload(imagem_bytes: bytes) -> ResultadoOCR:
    if not imagem_bytes:
        return {
            "texto_bruto": "",
            "matricula_normalizada": None,
            "valida": False,
            "motor": "easyocr",
            "erro": "Nenhuma imagem foi enviada para OCR.",
        }

    imagem_para_ocr = imagem_bytes
    motor = "easyocr"

    try:
        recorte = _recortar_matricula_com_yolo(imagem_bytes)
    except ModuleNotFoundError:
        recorte = None
    except Exception:  # pragma: no cover - protecao de runtime
        recorte = None

    if recorte:
        imagem_para_ocr = recorte
        motor = "easyocr+yolo"

    try:
        fragmentos = _extrair_texto_com_easyocr(imagem_para_ocr)
    except ModuleNotFoundError as exc:
        return {
            "texto_bruto": "",
            "matricula_normalizada": None,
            "valida": False,
            "motor": motor,
            "erro": str(exc),
        }
    except Exception as exc:  # pragma: no cover - protecao de runtime
        return {
            "texto_bruto": "",
            "matricula_normalizada": None,
            "valida": False,
            "motor": motor,
            "erro": f"Falha ao processar a imagem com OCR: {exc}",
        }

    texto_bruto = " ".join(fragmentos).strip()

    # Nivel A: tentar normalizar cada fragmento individualmente.
    # So faz sentido para fragmentos curtos; em texto longo pode normalizar os 6 primeiros
    # caracteres e gerar falso positivo (ex: "Fatura ...").
    melhor_fragmento: tuple[tuple[int, int, int], str] | None = None
    for fragmento in fragmentos:
        if len(fragmento) > 20:
            continue
        matricula = normalizar_matricula(fragmento)
        if not matricula:
            continue

        texto_limpo = _limpar_texto(fragmento)
        ruido = len(fragmento) - len(texto_limpo)
        excesso = max(0, len(texto_limpo) - 6)
        score = (excesso, ruido, len(fragmento))

        if melhor_fragmento is None or score < melhor_fragmento[0]:
            melhor_fragmento = (score, matricula)

    if melhor_fragmento:
        resultado: ResultadoOCRComRecorte = {
            "texto_bruto": texto_bruto,
            "matricula_normalizada": melhor_fragmento[1],
            "valida": True,
            "motor": motor,
            "erro": None,
        }
        if recorte:
            resultado["imagem_recortada"] = recorte
        return resultado

    # Nivel B: procurar candidatos no meio de texto misturado (faturas, stands, etc.).
    # Evita falsos positivos ao exigir separadores OU 6 caracteres exatos.
    padrao_rigoroso = r"\b(?:[A-Z0-9]{6}|[A-Z0-9]{2}[-\s._]+[A-Z0-9]{2}[-\s._]+[A-Z0-9]{2})\b"
    texto_upper = texto_bruto.upper()
    candidatos = list(re.finditer(padrao_rigoroso, texto_upper))

    melhor: tuple[tuple[int, int, int, int], str] | None = None
    for candidato in candidatos:
        trecho = candidato.group(0)
        matricula = normalizar_matricula(trecho)
        if not matricula:
            continue

        start = candidato.start()

        # Guard contra casos do tipo "DE 2020" -> "DE 20 20".
        # Se o candidato so usa espacos e o match contem 2 blocos numericos iguais (ex: 20 20),
        # e muito provavel que seja um ano/valor partido.
        so_espacos = (" " in trecho) and not any(sep in trecho for sep in "-._")
        if so_espacos:
            blocos_trecho = re.findall(r"[A-Z0-9]{2}", trecho)
            if len(blocos_trecho) == 3 and blocos_trecho[1].isdigit() and blocos_trecho[2].isdigit():
                if blocos_trecho[1] == blocos_trecho[2]:
                    continue

        # Preferir candidatos que ja parecem matricula (tem separadores classicos).
        if "-" in trecho:
            penalizacao_sem_separador = 0
        elif any(sep in trecho for sep in " ._"):
            penalizacao_sem_separador = 1
        else:
            penalizacao_sem_separador = 2

        preferencia_separador = 0
        if "." in trecho or "_" in trecho:
            preferencia_separador = 1

        penalizacao_nao_alfanumerico = sum(1 for ch in trecho if not ch.isalnum())
        score = (
            penalizacao_sem_separador,
            preferencia_separador,
            penalizacao_nao_alfanumerico,
            start,
        )

        if melhor is None or score < melhor[0]:
            melhor = (score, matricula)

    matricula_final = melhor[1] if melhor else None

    # Nivel C: heuristica de blocos (mata leituras duplas e ruído de caracteres soltos).
    if not matricula_final:
        texto_sem_isolados = re.sub(r"\b[A-Z0-9]\b", " ", texto_upper)
        blocos = re.findall(r"\b[A-Z0-9]{2}\b", texto_sem_isolados)

        blocos_unicos: list[str] = []
        for bloco in blocos:
            if not blocos_unicos or blocos_unicos[-1] != bloco:
                blocos_unicos.append(bloco)

        for i in range(len(blocos_unicos) - 2):
            candidato_trio = "".join(blocos_unicos[i : i + 3])
            # Requer pelo menos um bloco com letras, para evitar falsos positivos tipo "20 20 20".
            if not any(any(ch.isalpha() for ch in bloco) for bloco in blocos_unicos[i : i + 3]):
                continue
            matricula_trio = normalizar_matricula(candidato_trio)
            if matricula_trio:
                matricula_final = matricula_trio
                break

    resultado_final: ResultadoOCRComRecorte = {
        "texto_bruto": texto_bruto,
        "matricula_normalizada": matricula_final,
        "valida": matricula_final is not None,
        "motor": motor,
        "erro": None
        if matricula_final
        else "Nao foi possivel encontrar uma matricula valida no meio do texto.",
    }
    if recorte:
        resultado_final["imagem_recortada"] = recorte
    return resultado_final


__all__ = [
    "ResultadoOCR",
    "ResultadoOCRComRecorte",
    "ler_matricula_de_upload",
    "normalizar_matricula",
    "obter_status_detector_matricula",
    "obter_status_motor_ocr",
    "validar_matricula",
]
