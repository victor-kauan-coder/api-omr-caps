from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
import tempfile # <--- IMPORTANTE: Adicione isso
from scanner_omr import ler_gabarito 

app = Flask(__name__)
CORS(app)

# NÃO SALVAMOS MAIS NA PASTA DO PROJETO PARA NÃO REINICIAR O LIVE SERVER
# UPLOAD_FOLDER = 'uploads' 

@app.route('/', methods=['GET'])
def health_check():
    return "<h1>Servidor OMR está Online! 🚀</h1>"

@app.route('/processar_cartao', methods=['POST'])
def processar():
    if 'file' not in request.files:
        return jsonify({"erro": "Nenhum arquivo enviado"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"erro": "Nome de arquivo vazio"}), 400

    # --- MUDANÇA AQUI: Salva no diretório temporário do Windows/Linux ---
    temp_dir = tempfile.gettempdir()
    filepath = os.path.join(temp_dir, "temp_upload_omr.jpg")
    
    try:
        file.save(filepath)
        print(f"📸 Processando imagem salva em: {filepath}")

        # Chama seu script
        resultado = ler_gabarito(filepath)
        
        # Remove o arquivo depois de usar para limpar o PC
        try:
            os.remove(filepath)
        except:
            pass

        if resultado:
            print("✅ Leitura:", resultado)
            return jsonify(resultado)
        else:
            return jsonify({"erro": "Falha na leitura do cartão."}), 500
            
    except Exception as e:
        print(f"🔥 Erro: {e}")
        return jsonify({"erro": str(e)}), 500

if __name__ == '__main__':
    # O Render define a porta automaticamente pela variável de ambiente PORT
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
