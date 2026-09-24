# Tarefa 3 — Classificação com ONNX e Universal ONNX Reader (Leitor)

Atividade da disciplina **Laboratório de Inovação e Automação** (LIA).

## Objetivo

A atividade parte de um classificador de sentimentos treinado com o dataset IMDB em
TensorFlow/Keras. O modelo foi convertido para **ONNX**, validado numericamente e integrado
a uma aplicação web denominada **Universal ONNX Reader**.

O leitor executa modelos ONNX diretamente no navegador com **ONNX Runtime Web**. Seu núcleo
é genérico: modelos desconhecidos podem ser carregados, inspecionados e executados em
**Raw Tensor Mode**. Quando existe um manifesto semântico compatível (`model.json`), adapters
específicos oferecem pré e pós-processamento apropriados à modalidade. 

Isso significa que, embora o Leitor ONNX tenha sido usado primariamente para analisar modelos 
textuais, também pode verificar .onnx que trabalhem com imagens. 

## Demo online

O **Universal ONNX Reader** está disponível online em:

**https://leitor-universal-onnx.vercel.app**

A aplicação executa os modelos ONNX diretamente no navegador utilizando ONNX Runtime Web. Os modelos e arquivos auxiliares selecionados pelo usuário são processados client-side.

Para testar o classificador desenvolvido nesta atividade, carregue simultaneamente os arquivos disponíveis em `examples/sentiment-imdb/`:

- `sentiment_imdb.onnx`
- `model.json`
- `vocab.json`

## Modelo desenvolvido

O notebook em `notebook/Tarefa_2_Classificacao_ONNX.ipynb` contém:

1. carregamento e preparação do IMDB;
2. definição e treinamento do classificador;
3. avaliação do modelo Keras;
4. exportação para ONNX com `tf2onnx`;
5. validação estrutural com `onnx`;
6. inferência com `onnxruntime`;
7. comparação numérica Keras × ONNX;
8. geração do `model.json` e `vocab.json`.

### Validação Keras × ONNX

A conversão preservou o comportamento numérico do modelo. Em testes realizados:

| Exemplo | Keras | ONNX | Diferença |
|---|---:|---:|---:|
| Texto positivo | 0.9175189137 | 0.9175189137 | 0 |
| Texto negativo | 0.0584003814 | 0.0584004223 | ~4.10 × 10⁻⁸ |

As pequenas diferenças observadas são compatíveis com aritmética de ponto flutuante.

## Universal ONNX Reader

A aplicação está em `leitor/` e foi desenvolvida em React + TypeScript.

Principais recursos:

- ONNX Runtime Web com inferência client-side;
- carregamento de `.onnx`, `model.json` e dependências;
- Overview e Inspector de inputs/outputs;
- metadados do arquivo ONNX;
- Raw Tensor Mode para modelos sem semântica conhecida;
- Diagnostics;
- manifesto extensível;
- registry de adapters de preprocessing e postprocessing;
- adapter de texto com tokenizer IMDB;
- adapter de imagem com resize, RGB/BGR, NCHW/NHWC e normalização;
- classificação binária e multiclasse;
- softmax e Top-K;
- Input Insights específicos para texto e imagem.

### Arquitetura

```text
                         Modelo ONNX
                              |
                 +------------+------------+
                 |                         |
            Generic Core               model.json
                 |                         |
       Loader / Inspector /          Semântica da tarefa
       Runtime / Raw Tensor          + preprocessing
                 |                         |
                 +------------+------------+
                              |
                        Adapter Registry
                              |
                    +---------+---------+
                    |                   |
                  Texto               Imagem
                    |                   |
             tokens / padding      resize / normalize
                    |                   |
                    +---------+---------+
                              |
                         ONNX Tensor
                              |
                      ONNX Runtime Web
                              |
                        Postprocessing
```

### O que significa “universal”

O leitor **não presume que todo ONNX contém informação suficiente para descobrir sozinho o
significado de seus tensores**. Um ONNX pode informar, por exemplo, `float32 [1,3,224,224]`
sem especificar se a imagem é RGB/BGR ou qual normalização foi usada.

Assim:

- qualquer modelo compatível com o ONNX Runtime Web pode ser tratado no nível genérico
  (carregamento, inspeção e Raw Tensor);
- interfaces semânticas e insights especializados são habilitados por manifestos/adapters;
- novos adapters podem ser adicionados sem reescrever o núcleo da aplicação.

## Executando o leitor

Requer Node.js e npm.

```bash
cd leitor
npm install
npm run dev
```

Abra no navegador o endereço mostrado pelo Vite.

A inferência ocorre localmente no navegador.

## Exemplo 1 — Texto / IMDB

Execute o notebook para gerar:

```text
modelo_onnx/
├── sentiment_imdb.onnx
├── model.json
└── vocab.json
```

Carregue os três arquivos simultaneamente no Leitor.

Teste:

```text
This movie was absolutely fantastic and I really loved it
```

Resultado de referência: aproximadamente `0.9175189` → **Positiva**.

Outro teste:

```text
This movie was terrible and boring. I hated every minute of it.
```

Resultado de referência: aproximadamente `0.0584004` → **Negativa**.

O Input Insights permite observar texto original, tokens, IDs, padding e tensor final.

### Limitação observada do modelo de texto

A tokenização usada pelo modelo é deliberadamente simples (`lowercase + split por whitespace`).
Pontuação pode, portanto, transformar uma palavra em token desconhecido. Isso é uma
característica/limitação do pipeline treinado e é mantida pelo Leitor para preservar a
compatibilidade com o modelo original.

## Exemplo 2 — Imagem / MobileNetV2

Para validar uma segunda modalidade, o Leitor foi testado com MobileNetV2/ImageNet:

```text
input  : float32 [batch, 3, 224, 224]
output : float32 [batch, 1000]
```

O adapter de imagem realizou:

```text
imagem
→ resize
→ RGB
→ normalização
→ NCHW
→ float32 [1,3,224,224]
→ ONNX
→ logits
→ softmax
→ Top-K
```

Uma imagem de Golden Retriever foi corretamente associada à classe ImageNet correspondente.

O MobileNetV2 é apenas um modelo externo de validação; o objeto principal da atividade é o
modelo IMDB criado no notebook.

## Estrutura da entrega

```text
.
├── README.md
├── .gitignore
├── notebook/
│   └── Tarefa_2_Classificacao_ONNX.ipynb
├── leitor/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── ...
└── examples/
    ├── sentiment-imdb/
    │   ├── model.json
    │   └── README.md
    └── mobilenetv2/
        ├── model.json
        └── README.md
```

## Tecnologias

- Python
- TensorFlow / Keras
- tf2onnx
- ONNX
- ONNX Runtime
- ONNX Runtime Web
- React
- TypeScript
- Vite

## Observação

Não versionar `node_modules/` ou `dist/`. As dependências do frontend são restauradas por
`npm install`.
