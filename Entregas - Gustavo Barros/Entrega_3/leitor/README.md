# ONNX Explorer

Universal ONNX Reader

Crie uma aplicação web chamada Universal ONNX Reader, destinada a carregar, inspecionar e executar modelos ONNX diretamente no navegador.

O projeto deve ser desenvolvido em React + TypeScript, com arquitetura modular e extensível.

Utilize ONNX Runtime Web (onnxruntime-web) para executar os modelos ONNX client-side.

Objetivo principal

A aplicação NÃO deve ser construída especificamente para sentiment analysis, IMDB ou para um único modelo.

Ela deve funcionar como um leitor e executor genérico de modelos ONNX.

O primeiro modelo usado para validar a aplicação será um classificador de sentimento IMDB baseado em:

Embedding

LSTM

Dense + ReLU

Dense + Sigmoid

Porém, a arquitetura deve permitir futuramente adicionar outros modelos, incluindo:

classificação de imagens;

classificação multiclasse;

regressão;

modelos tabulares;

outros modelos de NLP;

detecção de objetos;

modelos que recebem tensores diretamente.

Não coloque lógica específica do IMDB dentro dos componentes genéricos da aplicação.

1. Conceito de Model Package

A aplicação deve aceitar um pacote de modelo contendo:

model.onnx
model.json
arquivos auxiliares opcionais


No nosso primeiro modelo, os arquivos serão:

sentiment_imdb.onnx
model.json
vocab.json


O arquivo .onnx contém o grafo computacional.

O model.json funciona como um manifesto, descrevendo o significado dos inputs/outputs e as regras necessárias de preprocessing e postprocessing.

Arquivos auxiliares, como vocab.json, são dependências declaradas pelo manifesto.

IMPORTANTE:

O .onnx deve poder ser aberto mesmo quando não existir model.json.

Nesse caso, a aplicação entra em Raw ONNX Mode, permitindo pelo menos inspeção técnica do modelo e, quando possível, execução através de tensores fornecidos manualmente.

2. Primeiro manifesto suportado

O primeiro model.json terá aproximadamente esta estrutura:

{
  "manifest_version": "1.0",

  "model": {
    "name": "IMDB Sentiment Classifier",
    "description": "Classificador binário de sentimento de avaliações.",
    "format": "onnx",
    "task": "text-classification"
  },

  "runtime": {
    "recommended": "onnxruntime-web",
    "opset": 18
  },

  "inputs": [
    {
      "name": "input",
      "dtype": "int32",
      "shape": ["batch", 200],
      "semantic": "token_ids"
    }
  ],

  "outputs": [
    {
      "name": "Identity:0",
      "dtype": "float32",
      "shape": ["batch", 1],
      "semantic": "probability"
    }
  ],

  "preprocessing": {
    "type": "text",

    "tokenizer": {
      "type": "imdb_word_index",
      "lowercase": true,
      "split": "whitespace",
      "vocabulary_file": "vocab.json",
      "vocabulary_size": 10000,
      "index_offset": 3,
      "unknown_token": 2,
      "padding_token": 0
    },

    "sequence": {
      "max_length": 200,
      "padding": "pre",
      "truncation": "pre"
    }
  },

  "postprocessing": {
    "type": "binary_classification",
    "threshold": 0.5,

    "classes": [
      {
        "id": 0,
        "label": "Negativa"
      },
      {
        "id": 1,
        "label": "Positiva"
      }
    ]
  }
}


Não hardcode essas informações no código.

Sempre que possível, leia os valores dinamicamente do manifesto.

3. Model Loader

Crie um módulo responsável pelo carregamento do pacote.

O usuário deve poder selecionar múltiplos arquivos de uma vez ou arrastá-los para uma área de drag-and-drop.

Exemplo:

sentiment_imdb.onnx
model.json
vocab.json


O loader deve:

identificar automaticamente o arquivo .onnx;

identificar model.json, se existir;

ler e validar o manifesto;

identificar dependências declaradas no manifesto;

encontrar arquivos auxiliares entre os arquivos enviados;

avisar claramente quando alguma dependência estiver faltando;

criar uma InferenceSession com ONNX Runtime Web;

manter todos os arquivos localmente no navegador.

Não envie o modelo, vocabulário ou dados de inferência para um backend.

A inferência deve ser client-side.

4. Privacidade

Exiba na interface uma indicação discreta:

Runs locally in your browser

Explique em tooltip ou texto secundário:

Models and inference data are processed locally and are not uploaded to a server.

Não afirme isso caso alguma implementação futura passe a utilizar servidor.

5. Interface principal

Crie uma interface moderna de ferramenta para desenvolvedores.

Use uma sidebar contendo:

Load Model

Overview

Inspector

Inference

Raw Tensor

Diagnostics

No topo, mostrar:

Universal ONNX Reader

e, quando um modelo estiver carregado:

nome;

task;

formato;

opset, quando disponível;

status do runtime.

Exemplo:

IMDB Sentiment Classifier
text-classification • ONNX • opset 18

● Runtime ready


6. Tela inicial / Load Model

Antes de carregar um modelo, apresente uma grande dropzone.

Texto:

Load an ONNX model

Subtexto:

Drop an ONNX model package here or select files from your computer.

Aceitar:

.onnx

.json

A aplicação não deve assumir que todo JSON seja um vocabulário.

Identifique model.json especificamente como manifesto e utilize as referências do manifesto para encontrar arquivos auxiliares.

Depois do upload, apresente os arquivos encontrados:

✓ sentiment_imdb.onnx
✓ model.json
✓ vocab.json


ou, em caso de erro:

✓ sentiment_imdb.onnx
✓ model.json
✕ vocab.json — required dependency missing


7. Overview

Depois que o modelo for carregado, mostrar um resumo.

Exemplo:

MODEL

IMDB Sentiment Classifier

Task
Text Classification

Format
ONNX

Opset
18

Runtime
ONNX Runtime Web

Status
Ready


Mostrar também:

INPUT

input
int32
[batch, 200]
token_ids


e:

OUTPUT

Identity:0
float32
[batch, 1]
probability


As informações devem vir do manifesto e/ou da sessão ONNX.

8. ONNX Inspector

Crie uma seção técnica chamada Inspector.

Ela deve mostrar informações que puderem ser obtidas diretamente do modelo/runtime.

No mínimo:

Inputs

Para cada input:

name;

dtype;

shape/dimensions.

Outputs

Para cada output:

name;

dtype;

shape/dimensions.

Diferencie visualmente:

ONNX metadata

de:

Manifest metadata

Isso é importante porque o usuário deve entender o que foi descoberto diretamente do modelo e o que foi declarado externamente pelo model.json.

Quando possível com as bibliotecas utilizadas, mostre informações adicionais do modelo.

Não invente informações que não puderem ser obtidas no browser.

9. Arquitetura do sistema de adapters

Implemente preprocessing e postprocessing através de adapters.

Evite componentes gigantes com vários if específicos de modelos.

Conceitualmente:

Manifest
   ↓
Adapter Registry
   ↓
Preprocessor
   ↓
ONNX Tensor
   ↓
InferenceSession
   ↓
Output Tensor
   ↓
Postprocessor
   ↓
UI Result


Crie uma estrutura semelhante a:

interface PreprocessingAdapter {
  supports(manifest: ModelManifest): boolean;

  preprocess(
    input: unknown,
    context: ModelContext
  ): Promise<PreparedInput>;
}


E:

interface PostprocessingAdapter {
  supports(manifest: ModelManifest): boolean;

  postprocess(
    outputs: Record<string, ort.Tensor>,
    context: ModelContext
  ): Promise<InferenceResult>;
}


Crie um registry para localizar o adapter apropriado.

O primeiro adapter será:

TextPreprocessingAdapter


com suporte inicial ao tokenizer:

imdb_word_index


O primeiro postprocessor será:

BinaryClassificationPostprocessor


Essa arquitetura deve permitir adicionar futuramente:

ImagePreprocessingAdapter
NumericPreprocessingAdapter
TabularPreprocessingAdapter
MulticlassClassificationPostprocessor
RegressionPostprocessor
ObjectDetectionPostprocessor


sem reescrever o núcleo da aplicação.

10. Implementação exata do tokenizer IMDB

Para o primeiro pacote, implemente o tokenizer descrito pelo manifesto.

O algoritmo precisa reproduzir esta lógica:

receber uma string;

converter para lowercase;

separar usando whitespace;

consultar cada palavra em vocab.json;

se a palavra não existir, usar unknown_token = 2;

se existir, usar:

vocab[word] + index_offset


onde:

index_offset = 3


se o índice resultante for maior ou igual a vocabulary_size, usar unknown_token;

truncar para no máximo 200 tokens;

usar pre truncation, removendo tokens do começo quando a sequência exceder o limite;

preencher com padding_token = 0;

usar pre padding, adicionando zeros no início;

produzir exatamente 200 valores.

IMPORTANTE:

Não remova pontuação.

Não use regex para limpar o texto.

Não implemente stemming.

Não implemente lemmatization.

Não use outro tokenizer NLP.

A intenção é reproduzir exatamente o preprocessing usado no modelo original:

text.toLowerCase().split(/\s+/)


Assim, por exemplo, "boring." deve permanecer "boring." e pode resultar em unknown_token.

11. Tensor int32

O modelo IMDB possui input:

input
tensor(int32)
[batch, 200]


Para uma única avaliação, produza:

[1, 200]


Crie o tensor corretamente usando ONNX Runtime Web.

Conceitualmente:

const tensor = new ort.Tensor(
  "int32",
  Int32Array.from(tokens),
  [1, 200]
);


Não converta automaticamente esse modelo para int64.

O tipo deve respeitar o input real do ONNX/manifesta.

12. Inferência

Para o modelo IMDB, a tela Inference deve detectar:

task = "text-classification"


e gerar uma interface de texto.

Mostrar:

Input text

com textarea.

Botão:

Run inference

Ao executar:

texto
↓
preprocessing adapter
↓
tensor int32 [1,200]
↓
ONNX Runtime Web
↓
Identity:0
↓
float
↓
postprocessing
↓
resultado


13. Binary Classification Postprocessor

O primeiro modelo retorna:

Identity:0
float32
[batch, 1]


O valor já representa a probabilidade da classe positiva porque a rede termina em Sigmoid.

Leia do manifesto:

threshold = 0.5


Se:

probability >= threshold


retorne a classe 1.

Caso contrário, classe 0.

Os labels devem ser obtidos do manifesto.

Para este modelo:

0 → Negativa
1 → Positiva


14. Resultado da inferência

Apresente o resultado de maneira visualmente clara.

Exemplo:

RESULT

Positiva

91.75%

Raw output
0.9175189


Mostrar também:

Input tensor
int32 [1, 200]

Output tensor
float32 [1, 1]


Inclua uma área expansível chamada:

Technical details

Nela mostrar:

input name;

input dtype;

input shape;

output name;

output dtype;

output shape;

raw output;

inference time.

15. Validação obrigatória

Precisamos conseguir usar este texto:

This movie was absolutely fantastic and I really loved it


O preprocessing deve produzir, ao final da sequência de 200 posições:

14
20
16
427
777
5
13
66
447
12


precedidos pelos zeros de padding necessários.

A inferência esperada do nosso modelo validado em Python é aproximadamente:

0.9175189


e:

Positiva


Não hardcode 0.9175189.

Ele deve ser realmente produzido pelo modelo ONNX.

Use esse valor somente como teste de paridade.

Também utilize como teste negativo:

This movie was terrible and boring. I hated every minute of it.


O preprocessing deve terminar aproximadamente em:

14
20
16
394
5
2
13
1800
175
786
7
2


O resultado esperado do modelo é aproximadamente:

0.0584004


e:

Negativa


Novamente, não hardcode o resultado.

16. Visualização dos tokens

Na tela de inferência, adicione uma seção opcional/expansível:

Preprocessing

Mostrar:

Original text
↓

Tokens
["this", "movie", "was", ...]

↓

Token IDs
[14, 20, 16, ...]

↓

Padding
[0, 0, 0, ..., 14, 20, 16, ...]

↓

Tensor
int32 [1, 200]


Isso é importante porque o Universal ONNX Reader também é uma ferramenta educacional e de debugging.

17. Raw Tensor Mode

Crie uma seção chamada:

Raw Tensor

Ela deve funcionar independentemente do manifesto, sempre que o ONNX puder ser carregado.

Liste todos os inputs do modelo.

Para cada input, mostrar:

name;

dtype;

shape.

Permitir que o usuário forneça valores manualmente.

Para tensores relativamente pequenos, aceitar arrays em JSON.

Exemplo:

[[1, 14, 20, 16]]


Antes de executar, validar:

tipo;

dimensões;

quantidade de elementos.

Para dimensões dinâmicas como:

unk__87


apresente de maneira amigável como:

dynamic


ou, quando o manifesto declarar que representa batch:

batch


Não trate unk__87 como erro.

18. Model without manifest

Se o usuário carregar somente:

some_model.onnx


não rejeite o modelo.

Mostrar:

ONNX model loaded successfully.

No model manifest was provided.

Semantic preprocessing and automatic task-specific UI are unavailable.
You can still inspect the model and use Raw Tensor mode.


O usuário deve conseguir acessar:

Overview técnico;

Inspector;

Raw Tensor;

Diagnostics.

A aba Inference pode explicar que uma interface semântica exige um manifesto compatível.

19. Diagnostics

Crie uma página Diagnostics.

Mostrar:

Runtime

ONNX Runtime Web
Ready


Model

Loaded


Manifest

Valid


ou:

Not provided


Dependencies

Exemplo:

vocab.json
Loaded


Inputs

input
int32
[dynamic, 200]


Outputs

Identity:0
float32
[dynamic, 1]


Last inference

Mostrar:

success/error;

execution time;

timestamp;

input shape;

output shape.

20. Tratamento de erros

Implemente mensagens claras para:

arquivo ONNX inválido;

manifesto JSON inválido;

versão de manifesto não suportada;

dependência faltante;

tokenizer não suportado;

preprocessing não suportado;

postprocessing não suportado;

dtype incompatível;

shape incompatível;

erro ao criar InferenceSession;

erro durante inferência;

output esperado não encontrado.

Nunca deixe apenas erros técnicos no console.

Mostre uma mensagem amigável na interface e mantenha detalhes técnicos em uma área expansível.

21. TypeScript

Não use any indiscriminadamente.

Crie tipos/interfaces para o manifesto.

Por exemplo:

interface ModelManifest {
  manifest_version: string;

  model: {
    name: string;
    description?: string;
    format: "onnx";
    task: string;
  };

  runtime?: {
    recommended?: string;
    opset?: number;
  };

  inputs: ManifestInput[];
  outputs: ManifestOutput[];

  preprocessing?: PreprocessingConfig;
  postprocessing?: PostprocessingConfig;
}


Crie também tipos apropriados para:

LoadedModelPackage
ModelContext
PreparedInput
InferenceResult
DiagnosticInfo


22. Organização do projeto

Estruture o código de forma semelhante a:

src/
│
├── components/
│   ├── model-loader/
│   ├── inspector/
│   ├── inference/
│   ├── raw-tensor/
│   └── diagnostics/
│
├── lib/
│   ├── onnx/
│   │   ├── session.ts
│   │   ├── model-loader.ts
│   │   └── tensor-utils.ts
│   │
│   ├── manifest/
│   │   ├── parser.ts
│   │   ├── validator.ts
│   │   └── types.ts
│   │
│   ├── preprocessing/
│   │   ├── registry.ts
│   │   ├── types.ts
│   │   └── text/
│   │       └── imdb-word-index.ts
│   │
│   └── postprocessing/
│       ├── registry.ts
│       ├── types.ts
│       └── binary-classification.ts
│
├── pages/
│
└── types/


Não é obrigatório seguir exatamente os nomes, mas mantenha a separação arquitetural.

23. Estado da aplicação

Mantenha um estado central contendo pelo menos:

loaded files
ONNX session
manifest
dependencies
model metadata
runtime status
last inference
errors


Não recrie desnecessariamente a InferenceSession a cada inferência.

A sessão deve permanecer carregada enquanto o modelo estiver ativo.

Inclua um botão:

Unload model

que limpe corretamente sessão, referências a arquivos, manifesto, resultados e estado associado.

24. Performance

O vocab.json inicial possui aproximadamente 1.6 MB e o ONNX aproximadamente 1.3 MB.

Não faça parsing repetido do vocabulário a cada inferência.

Carregue o vocabulário uma vez e mantenha-o em memória enquanto o modelo estiver ativo.

Mostre estado de carregamento durante:

Loading model...
Initializing ONNX Runtime...
Loading dependencies...
Ready


A interface não deve parecer travada.

25. Design

Quero aparência de ferramenta profissional para ML/developers, não de landing page promocional.

Use:

layout limpo;

sidebar;

cards;

boa hierarquia tipográfica;

suporte a dark mode;

monospace para tensors, shapes e nomes de operadores;

badges para dtype, task e runtime;

estados claros de success/warning/error.

Evite:

gradientes exagerados;

textos promocionais;

excesso de animações;

elementos decorativos sem função.

Priorize informação técnica e usabilidade.

26. Primeiro objetivo de funcionamento

Considere a primeira versão concluída quando for possível:

abrir a aplicação;

selecionar sentiment_imdb.onnx;

selecionar model.json;

selecionar vocab.json;

carregar o ONNX com ONNX Runtime Web;

reconhecer o manifesto;

carregar o vocabulário;

identificar text-classification;

mostrar automaticamente uma interface de texto;

inserir:

This movie was absolutely fantastic and I really loved it


converter corretamente para int32 [1,200];

executar o ONNX no navegador;

obter aproximadamente:

0.9175189


mostrar:

Positiva
91.75%


permitir visualizar preprocessing e tensor;

permitir inspecionar inputs/outputs;

permitir Raw Tensor Mode;

executar tudo localmente no navegador.

27. Princípio arquitetural fundamental

Ao implementar qualquer funcionalidade, pergunte:

“Isso funciona apenas para o IMDB ou faz parte de uma abstração que poderá atender outros modelos ONNX?”

Código específico do tokenizer IMDB pode existir no adapter:

imdb-word-index.ts


Código específico de classificação binária pode existir no postprocessor:

binary-classification.ts


Mas:

ModelLoader
ONNXSession
Inspector
RawTensor
ManifestParser
InferenceEngine
AdapterRegistry


devem permanecer genéricos.

O objetivo de longo prazo é que adicionar suporte a um novo tipo de modelo signifique principalmente adicionar novos adapters/configurações, e não reescrever o aplicativo.

28. Implementação

Implemente agora a primeira versão funcional completa.

Não crie apenas mockups.

Instale e utilize onnxruntime-web.

A inferência precisa realmente executar o arquivo .onnx fornecido pelo usuário no navegador.

Não crie backend de inferência.

Não substitua o modelo por respostas simuladas.

Não hardcode as probabilidades dos casos de teste.

Depois de implementar, revise especificamente:

criação da InferenceSession;

construção do tensor int32;

shape [1,200];

correspondência do input input;

leitura do output Identity:0;

tokenizer IMDB;

offset +3;

unknown token 2;

vocabulary limit 10000;

pre-padding;

pre-truncation;

threshold 0.5.

O resultado deve ser uma primeira implementação real do Universal ONNX Reader, usando o IMDB Sentiment Classifier como modelo de validação, e não uma aplicação IMDB disfarçada de leitor universal.

This project was built with [Lovable](https://lovable.dev).

## Build with Lovable

Continue developing this project in the [Lovable editor](https://lovable.dev/projects/7dbc902a-288f-4782-8615-37da21e5e3b4).

- **Ship faster**: describe what you want to build and Lovable handles the code.
- **Stay in sync**: every change made in Lovable is committed straight to this repository.
- **Full ownership**: this code is yours. Push to `main` on GitHub and your changes sync back into Lovable, ready for your next prompt.

## Development

Prefer working locally? You need Node.js and npm — [install with nvm](https://github.com/nvm-sh/nvm#installing-and-updating).

```sh
git clone <this-repository-url>
cd <repository-name>
npm i
npm run dev
```
