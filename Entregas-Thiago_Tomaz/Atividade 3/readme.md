# 🎬 IMDb Sentiment Analysis & Universal ONNX Inference Web App

Pipeline de ponta a ponta para Processamento de Linguagem Natural (NLP) e Visão Computacional. O projeto abrange desde o treinamento e calibração de uma rede neural convolucional (Conv1D) em TensorFlow/Keras para análise de sentimento, passando pela conversão otimizada para o padrão aberto **ONNX** via `tf2onnx`, até a inferência em tempo real e de alto desempenho no navegador via **ONNX Runtime Web**.

🔗 **Demonstração Online no Lovable:** [https://onnx-insight.lovable.app](https://onnx-insight.lovable.app)

---

## 📌 Funcionalidades Principais

- **Modelo de Sentimento IMDb Otimizado:** Rede neural convolucional 1D com camadas de Embedding, Conv1D, MaxPool e Dense, treinada no clássico benchmark de 50.000 avaliações de filmes.
- **Exportação Estável para ONNX:** Pipeline de serialização com `@tf.function` e `tf2onnx.convert.from_function` contornando restrições de compatibilidade entre Keras 3 e Protobuf.
- **Execução 100% Client-Side:** Todas as predições rodam diretamente no navegador do usuário com WebAssembly/WebGL através do `onnxruntime-web`, sem envio de dados ou arquivos para servidores externos.
- **Suporte Multimodal Universal:**
  - **Texto (NLP):** Tokenização automática de sequências, truncamento/padding uniforme e mapeamento léxico com suporte opcional a `vocab.json`.
  - **Tradução Automática (PT ⇄ EN):** Módulo de tradução transparente para permitir entradas de texto em português em modelos com vocabulário em inglês, preservando a visualização original.
  - **Visão Computacional (Imagens e Vídeos):** Detecção automática de tensores `NHWC` (TensorFlow/Keras) e `NCHW` (PyTorch), normalização configurável (`[0, 1]`, `[-1, 1]`, `[0, 255]`) e extração uniforme de frames de vídeo.

---

## 🏗️ Arquitetura da Rede Neural (Texto / IMDb)

| Camada | Tipo | Formato de Saída / Detalhes |
|---|---|---|
| **Input** | `layers.Input` | `(None, 250)` — Sequências de inteiros (`int32`) |
| **Embedding** | `layers.Embedding` | `(None, 250, 64)` — Vocabulário de 10.000 termos |
| **Conv1D (1)** | `layers.Conv1D` | `(None, 246, 64)`, Kernel = 5, ReLU |
| **Pooling (1)** | `layers.MaxPooling1D` | `(None, 61, 64)`, Pool Size = 4 |
| **Conv1D (2)** | `layers.Conv1D` | `(None, 57, 64)`, Kernel = 5, ReLU |
| **Global Pool**| `layers.GlobalMaxPooling1D` | `(None, 64)` — Extração de n-gramas dominantes |
| **Dense (1)** | `layers.Dense` + `Dropout` | `(None, 64)`, ReLU, Dropout = 0.5 |
| **Output** | `layers.Dense` | `(None, 1)`, Ativação Sigmoide (`float32`) |

---

## 🌐 Como Usar na Plataforma Web

1. Acesse o aplicativo: [https://onnx-insight.lovable.app](https://onnx-insight.lovable.app).
2. Carregue o arquivo compilado `modelo_imdb.onnx`.
3. Envie o arquivo de mapeamento de classes `labels.txt` contendo:
   - Linha 1: `Negativo`
   - Linha 2: `Positivo`
4. Digite ou cole qualquer resenha (em inglês ou em português com a opção de tradução ativa) e clique em **Analisar**.
5. Para modelos de imagem e vídeo, selecione o arquivo correspondente e ajuste as opções de normalização e formato de tensor (`NHWC` / `NCHW`) na interface.

