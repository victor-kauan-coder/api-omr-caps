import cv2
import numpy as np
from imutils.contours import sort_contours
import os

# --- FUNÇÕES UTILITÁRIAS (Igual ao anterior) ---
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts):
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (maxWidth, maxHeight))

# --- LÓGICA DE PROCESSAMENTO DO BLOCO ---
def processar_bloco_saude(cnts, thresh_img, offset_questao):
    respostas_bloco = {}
    
    # 7 Opções agora!
    letras = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
    
    if len(cnts) == 0: return {}
    
    # Ordena de cima para baixo
    cnts = sort_contours(cnts, method="top-to-bottom")[0]

    # Agrupa em linhas de 7 bolhas
    questoes = []
    linha_atual = [cnts[0]]
    
    for i in range(1, len(cnts)):
        c_atual = cnts[i]
        c_anterior = cnts[i-1]
        (_, y_atual, _, _) = cv2.boundingRect(c_atual)
        (_, y_anterior, _, _) = cv2.boundingRect(c_anterior)
        
        # Tolerância de alinhamento vertical
        if abs(y_atual - y_anterior) < 20:
            linha_atual.append(c_atual)
        else:
            linha_atual = sort_contours(linha_atual, method="left-to-right")[0]
            # Aceita se tiver 7 bolhas (padrão do novo cartão)
            # Se a foto estiver ruim, pode achar 6 ou 8, então usamos >= 5 para segurança
            if len(linha_atual) >= 6: 
                questoes.append(linha_atual)
            linha_atual = [c_atual]
            
    # Adiciona a última linha
    if len(linha_atual) >= 6:
        questoes.append(sort_contours(linha_atual, method="left-to-right")[0])

    # Leitura dos Pixels
    for (q_idx, linha) in enumerate(questoes):
        pixels_por_letra = []
        
        # Garante que só lemos até a 7ª bolha se houver ruído extra
        linha_processar = linha[:7] 
        
        for c in linha_processar:
            (x, y, w, h) = cv2.boundingRect(c)
            roi = thresh_img[y:y+h, x:x+w]
            total = cv2.countNonZero(roi)
            pixels_por_letra.append(total)
        
        valores_ordenados = sorted(pixels_por_letra, reverse=True)
        max_val = valores_ordenados[0]
        
        respostas_detectadas = []
        
        # Limiar de ruído
        if max_val > 50:
            # Pega o índice vencedor
            idx_vencedor = pixels_por_letra.index(max_val)
            if idx_vencedor < len(letras):
                respostas_detectadas.append(letras[idx_vencedor])
            
            # Verifica Múltipla Escolha (85% de proximidade)
            for i, val in enumerate(pixels_por_letra):
                if i != idx_vencedor and i < len(letras):
                    if val >= (max_val * 0.85):
                        respostas_detectadas.append(letras[i])
            
            respostas_detectadas.sort()

        num_q = offset_questao + q_idx + 1
        respostas_bloco[f"Q{num_q}"] = respostas_detectadas

    return respostas_bloco

def ler_gabarito(caminho_imagem):
    if not os.path.exists(caminho_imagem):
        print("Erro: Arquivo não encontrado.")
        return None

    # 1. Carregar e Pré-processar
    image = cv2.imread(caminho_imagem)
    if image is None: return None
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 30, 150) 

    # 2. Âncoras (4 Cantos)
    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidatos = []
    for c in cnts:
        if cv2.contourArea(c) > 50:
            (x, y, w, h) = cv2.boundingRect(c)
            ar = w / float(h)
            if 0.7 <= ar <= 1.4 and w > 10:
                candidatos.append(c)
    
    if len(candidatos) < 4:
        print(f"Erro: Achei apenas {len(candidatos)} âncoras.")
        return None

    # Ordenação das âncoras
    pontos = []
    for c in candidatos:
        M = cv2.moments(c)
        if M["m00"] != 0:
            pontos.append([int(M["m10"]/M["m00"]), int(M["m01"]/M["m00"])])
    
    pontos = np.array(pontos)
    soma = pontos.sum(axis=1)
    diff = np.diff(pontos, axis=1)
    pts_finais = np.array([pontos[np.argmin(soma)], pontos[np.argmin(diff)], 
                           pontos[np.argmax(soma)], pontos[np.argmax(diff)]], dtype="float32")

    # 3. Transformação de Perspectiva
    warped_gray = four_point_transform(gray, pts_finais)
    h_img, w_img = warped_gray.shape

    # 4. Tratamento de Imagem (Tinta)
    thresh_ink = cv2.adaptiveThreshold(warped_gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (4, 4))
    thresh_cleaned = cv2.morphologyEx(thresh_ink, cv2.MORPH_OPEN, kernel)

    # 5. Localizar Bolhas
    paper_edged = cv2.Canny(warped_gray, 30, 150)
    cnts, _ = cv2.findContours(paper_edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    col_esquerda = []
    col_direita = []
    meio = w_img // 2

    for c in cnts:
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        # Filtro: w >= 20 garante que pegamos a bolha inteira
        if w >= 20 and h >= 20 and ar >= 0.6 and ar <= 1.4:
            centro_x = x + (w // 2)
            if centro_x < meio:
                col_esquerda.append(c)
            else:
                col_direita.append(c)

    # 6. Processar Colunas
    # Coluna 1: Q1 a Q14 (Offset 0)
    gabarito_esq = processar_bloco_saude(col_esquerda, thresh_cleaned, 0)
    
    # Coluna 2: Q15 a Q28 (Offset 14)
    gabarito_dir = processar_bloco_saude(col_direita, thresh_cleaned, 14)
    
    # Unir e Ordenar
    final = {**gabarito_esq, **gabarito_dir}
    chaves_ordenadas = sorted(final.keys(), key=lambda k: int(k[1:]))
    return {k: final[k] for k in chaves_ordenadas}

if __name__ == "__main__":
    # Teste com o novo cartão preenchido
    resultado = ler_gabarito("teste3.jpeg")
    if resultado:
        print(resultado)