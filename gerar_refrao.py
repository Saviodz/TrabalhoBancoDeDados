import os
import csv
import torch
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer, util

# ============================================================
# CONFIGURAÇÕES
# ============================================================

PASTA_GPT = "musica_gpt_dataset"
PASTA_ENG = "musica_engenheiros"

MODELO_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ============================================================
# FUNÇÃO PARA CARREGAR CSVs
# ============================================================

def carregar_csvs(pasta):
    musicas = []
    
    for arquivo in os.listdir(pasta):
        if not arquivo.endswith(".csv"):
            continue

        caminho = os.path.join(pasta, arquivo)

        try:
            with open(caminho, encoding="utf-8") as f:
                leitor = csv.DictReader(f)
                for linha in leitor:
                    if "Musica" in linha and "Letra" in linha:
                        musicas.append({
                            "arquivo": arquivo,
                            "musica": linha["Musica"],
                            "texto_limpo": linha["Letra"]
                        })
            print(f"Carregado: {arquivo}")
        except Exception as e:
            print(f"[ERRO] Falha ao carregar {arquivo}: {e}")

    return musicas


# ============================================================
# CARREGANDO MÚSICAS
# ============================================================

print("\n=== CARREGANDO MÚSICAS GPT ===")
df_gpt = carregar_csvs(PASTA_GPT)

print("\n=== CARREGANDO MÚSICAS ENGENHEIROS ===")
df_eng = carregar_csvs(PASTA_ENG)

# ============================================================
# REMOVENDO DUPLICATAS POR TEXTO
# ============================================================

def remover_duplicatas(lista):
    vistos = set()
    nova_lista = []
    for item in lista:
        texto = item["texto_limpo"].strip()
        if texto not in vistos:
            vistos.add(texto)
            nova_lista.append(item)
    return nova_lista

df_gpt = remover_duplicatas(df_gpt)
df_eng = remover_duplicatas(df_eng)

print(f"\nGPT total (sem duplicatas): {len(df_gpt)} músicas")
print(f"Engenheiros total (sem duplicatas): {len(df_eng)} músicas")


# ============================================================
# GERANDO EMBEDDINGS
# ============================================================

print("\n=== INICIALIZANDO MODELO IA ===")
device = "cuda" if torch.cuda.is_available() else "cpu"
modelo = SentenceTransformer(MODELO_EMBEDDING).to(device)

def gerar_embeddings(lista):
    textos = [m["texto_limpo"] for m in lista]
    return modelo.encode(textos, convert_to_tensor=True, show_progress_bar=True)

print("\nGerando embeddings GPT...")
emb_gpt = gerar_embeddings(df_gpt)

print("\nGerando embeddings Engenheiros...")
emb_eng = gerar_embeddings(df_eng)


# ============================================================
# COMPARANDO SIMILARIDADES
# ============================================================

print("\n=== COMPARANDO ===\n")

for idx, musica_gpt in enumerate(df_gpt):

    texto_embedding = emb_gpt[idx]

    # Calcular similaridade com todas dos Engenheiros
    similaridades = util.cos_sim(texto_embedding, emb_eng)[0]

    # Pegar top 3 sem repetição
    top_k = torch.topk(similaridades, 3)

    print("------------------------------------------------------")
    print(f" MÚSICA GPT: {musica_gpt['musica']}")
    print("Mais semelhantes dos Engenheiros:")

    usados = set()
    count = 0

    for score_idx in top_k.indices.tolist():
        nome = df_eng[score_idx]['musica']

        if nome not in usados:
            usados.add(nome)
            similaridade = float(similaridades[score_idx]) * 100
            print(f" → {nome} | Similaridade: {similaridade:.1f}%")
            count += 1

        if count >= 3:
            break

print()
