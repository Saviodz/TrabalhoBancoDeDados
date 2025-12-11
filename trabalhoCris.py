# -*- coding: utf-8 -*-
"""AnaliseLyrics.py
Análise de Letras e Similaridade Semântica
Autor: [Seu Nome]
"""

import os
import re
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sentence_transformers import SentenceTransformer, util
import torch
import nltk

# Garante que os recursos necessários do NLTK estejam presentes
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class AnalisadorMusical:
    def __init__(self, usuario=None, repositorio=None, path_alvo=''):
        self.base_url = f"https://api.github.com/repos/{usuario}/{repositorio}/contents/{path_alvo}"
        self.dataset = None
        self.stop_words = self._configurar_stopwords()
        self.modelo_nlp = None  # Carregamento sob demanda
        self.embeddings = None

        # Definição do léxico para análise de sentimento
        self.lexico_temas = {
            'Melancolia': {
                "triste", "tristeza", "choro", "lágrima", "angústia", "melancolia", "dor",
                "solidão", "solitário", "abandono", "desespero", "vazio", "escuridão", "sombra",
                "mágoa", "sofrimento", "saudade", "adeus", "perda", "fim", "ruína", "fracasso",
                "frio", "cinza", "silêncio", "amargura", "medo", "ansiedade", "desilusão",
                "cansaço", "tédio", "isolamento", "negro", "agonia", "lamentação", "pesares",
                "desânimo", "derrota", "culpa", "remorso", "soturno", "abismo", "morte", "ferido"
            },
            'Positividade': {
                "alegria", "feliz", "sorriso", "esperança", "luz", "sol", "paz", "harmonia",
                "amor", "carinho", "abraço", "força", "coragem", "entusiasmo", "positividade",
                "bondade", "gratidão", "sorte", "prosperidade", "vitória", "conquista", "beleza",
                "energia", "leveza", "otimismo", "confiança", "fé", "renascer", "recomeço",
                "amanhecer", "celebrar", "sonho", "sucesso", "evolução", "florescer", "colorido",
                "encanto", "inspiração", "vida", "plenitude", "radiante", "iluminado", "benção",
                "suave", "doçura", "união", "amizade", "melhorar"
            },
            'Reflexão': {
                "existência", "tempo", "passado", "futuro", "memória", "consciência", "razão",
                "sabedoria", "verdade", "propósito", "sentido", "filosofia", "destino", "universo",
                "infinito", "eternidade", "transcendência", "metáfora", "dualidade", "paradoxo",
                "ideia", "perspectiva", "sensação", "experiência", "complexo", "realidade",
                "subjetivo", "abstrato", "profundo", "ética", "moral", "origem", "ser", "natureza",
                "indagação", "causa", "efeito", "caos", "compreensão", "alma", "espírito", "mente"
            }
        }

    def _configurar_stopwords(self):
        """Configura a lista de palavras a serem ignoradas."""
        lista = stopwords.words('portuguese')
        extras = ['pra', 'tá', 'tô', 'né', 'aí', 'então', 'vai', 'vou', 'ser', 'ter']
        lista.extend(extras)
        return set(lista)  # Set é mais rápido para busca

    def carregar_dados(self, pasta_local="musica_engenheiros"):
        """Carrega e consolida arquivos CSV de um diretório local."""
        print(f"[Sistema] Lendo arquivos da pasta local: {pasta_local}")

        if not os.path.isdir(pasta_local):
            print("[Erro] Diretório não encontrado:", pasta_local)
            return

        arquivos = [f for f in os.listdir(pasta_local) if f.endswith(".csv")]
        if not arquivos:
            print("[Erro] Nenhum arquivo CSV encontrado na pasta.")
            return

        dfs = []
        print(f"[Sistema] Encontrados {len(arquivos)} arquivos para leitura.\n")

        for arq in arquivos:
            caminho = os.path.join(pasta_local, arq)
            try:
                df_temp = pd.read_csv(caminho)
                dfs.append(df_temp)
                print(f"  ✔ Carregado: {arq}")
            except Exception as e:
                print(f"  ⚠ Erro ao ler {arq}: {e}")

        if dfs:
            self.dataset = pd.concat(dfs, ignore_index=True)

            # pré-processamento
            if 'Letra' in self.dataset.columns:
                self.dataset['texto_processado'] = self.dataset['Letra'].apply(self._sanitizar_texto)
                print(f"\n[Sucesso] Base carregada com {len(self.dataset)} registros.")
            else:
                print("\n[Erro] Coluna 'Letra' não encontrada nos arquivos. Verifique o CSV.")

    @staticmethod
    def _sanitizar_texto(texto):
        """Limpeza de strings: remove caracteres especiais e normaliza espaços."""
        if not isinstance(texto, str):
            return ""
        texto = texto.lower()
        texto = re.sub(r'[^\w\sáàâãéêíóôõúç]', ' ', texto)
        return re.sub(r'\s+', ' ', texto).strip()

    def analise_frequencia(self, top_n=10):
        """Executa análise de frequência simples e TF-IDF."""
        if self.dataset is None:
            return

        print("\n--- Estatísticas Textuais ---")

        # Bag of Words
        vec_count = CountVectorizer(stop_words=list(self.stop_words), max_features=top_n)
        X_count = vec_count.fit_transform(self.dataset['texto_processado'])
        freq_total = X_count.sum(axis=0)

        print(f"\n[Top {top_n} Palavras Recorrentes]")
        palavras = [(word, freq_total[0, idx]) for word, idx in vec_count.vocabulary_.items()]
        for p, q in sorted(palavras, key=lambda x: x[1], reverse=True):
            print(f" > {p}: {q}")

        # TF-IDF
        vec_tfidf = TfidfVectorizer(stop_words=list(self.stop_words), max_features=top_n)
        X_tfidf = vec_tfidf.fit_transform(self.dataset['texto_processado'])
        score_total = X_tfidf.sum(axis=0)

        print(f"\n[Top {top_n} Termos Relevantes (TF-IDF)]")
        termos = [(word, score_total[0, idx]) for word, idx in vec_tfidf.vocabulary_.items()]
        for p, s in sorted(termos, key=lambda x: x[1], reverse=True):
            print(f" > {p}: {s:.2f}")

    def classificar_tematicas(self):
        """Classifica cada música baseada no léxico definido."""
        if self.dataset is None:
            return

        print("\n[Processando] Classificando temáticas líricas...")

        def _definir_classe(texto):
            if not texto:
                return "Indefinido"
            tokens = texto.split()
            scores = Counter()

            for tema, keywords in self.lexico_temas.items():
                scores[tema] = sum(1 for t in tokens if t in keywords)

            if not scores or scores.most_common(1)[0][1] == 0:
                return "Neutro/Indefinido"

            return scores.most_common(1)[0][0]

        self.dataset['Classificacao'] = self.dataset['texto_processado'].apply(_definir_classe)

        resumo = self.dataset['Classificacao'].value_counts()
        print("\n--- Distribuição Temática ---")
        print(resumo)

        # Plot
        resumo.plot(kind='bar', color=['#3498db', '#e74c3c', '#2ecc71', '#95a5a6'], figsize=(8, 5))
        plt.title("Perfil Temático das Composições")
        plt.ylabel("Qtd. Músicas")
        plt.xticks(rotation=0)
        plt.show()

        self._mostrar_exemplos()

    def _mostrar_exemplos(self, n=3):
        print("\n--- Amostragem por Categoria ---")
        for categoria in self.lexico_temas.keys():
            filtro = self.dataset[self.dataset['Classificacao'] == categoria]
            if not filtro.empty:
                print(f"\nCategoria: {categoria}")
                amostras = filtro['Musica'].sample(min(n, len(filtro)))
                for m in amostras:
                    print(f"  • {m}")

    def inicializar_ia(self):
        """Carrega o modelo de embeddings (apenas se necessário)."""
        if self.modelo_nlp is None:
            print("\n[IA] Carregando modelo Transformer (pode demorar)...")
            self.modelo_nlp = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            print("[IA] Gerando vetores de características...")
            self.embeddings = self.modelo_nlp.encode(
                self.dataset['texto_processado'].tolist(),
                convert_to_tensor=True,
                show_progress_bar=True
            )

    def recomendar_similares(self, titulo_alvo, top_k=5):
    #"""Sistema de recomendação baseado em similaridade de cosseno."""
        if self.dataset is None:
            return
        if self.modelo_nlp is None:
            self.inicializar_ia()

        # Busca pelo título na coluna correta
        busca = self.dataset[self.dataset['Musica'].str.lower() == titulo_alvo.lower().strip()]
        
        if busca.empty:
            print(f"\n[Aviso] Música '{titulo_alvo}' não localizada no acervo.")
            return

        idx_alvo = busca.index[0]
        nome_real = self.dataset.loc[idx_alvo, 'Musica']

        # Cálculo vetorial
        scores = util.cos_sim(self.embeddings[idx_alvo], self.embeddings)[0]
        top_results = torch.topk(scores, k=50)  # Busca ampla para filtro posterior

        print(f"\n--- Recomendações baseadas em: '{nome_real}' ---")

        encontrados = 0
        for score, idx in zip(top_results.values, top_results.indices):
            idx = int(idx)
            if idx == idx_alvo:
                continue

            candidato = self.dataset.loc[idx, 'Musica']
            album = self.dataset.loc[idx, 'Álbum'] if 'Álbum' in self.dataset.columns else "Desconhecido"

            # Filtro de duplicatas nominais
            if candidato.lower().strip() == nome_real.lower().strip():
                continue

            print(f"• {candidato} ({album}) | Match: {score:.1%}")
            encontrados += 1
            if encontrados >= top_k:
                break


# ==============================================================================  
# EXECUÇÃO DO PROGRAMA  
# ==============================================================================  
if __name__ == "__main__":
    # Instancia a classe sem GitHub
    app = AnalisadorMusical()
    
    # Carrega dados da pasta local
    app.carregar_dados("musica_engenheiros")
    app.inicializar_ia()
    if app.dataset is not None:
        # 1. Análises estatísticas
        app.analise_frequencia()

        # 2. Classificação das temáticas
        app.classificar_tematicas()
        

        # 3. Recomendações por Similaridade (IA)
        print("\n--- Recomendações ---")
        print(app.dataset['Musica'].head())
        app.recomendar_similares("Nau À Deriva")
        

    else:
        print("Encerrando programa: nenhum dado encontrado na pasta.")
