# Exemplo principal — IMDB Sentiment Classifier

Os arquivos `sentiment_imdb.onnx` e `vocab.json` são gerados pelo notebook
`../../notebook/Tarefa_2_Classificacao_ONNX.ipynb`.

Após executar as células de exportação no Colab, copie para esta pasta:

- `sentiment_imdb.onnx`
- `vocab.json`

O `model.json` já está incluído como referência.

Teste positivo de referência:

`This movie was absolutely fantastic and I really loved it`

Saída ONNX observada: aproximadamente `0.9175189` → **Positiva**.

Teste negativo de referência:

`This movie was terrible and boring. I hated every minute of it.`

Saída ONNX observada: aproximadamente `0.0584004` → **Negativa**.
