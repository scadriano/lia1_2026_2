# Validação de universalidade — MobileNetV2 / ImageNet

Este exemplo foi usado apenas para validar que o mesmo leitor também processa modelos de visão.

Modelo testado:
`mobilenetv2-12-qdq.onnx` (MobileNetV2 quantizado, ImageNet-1K).

Contrato observado no Inspector:

- Input: `input`, `float32`, `[batch, 3, 224, 224]`
- Output: `output`, `float32`, `[batch, 1000]`
- Layout: NCHW
- Cor: RGB
- Normalização ImageNet
- Pós-processamento: softmax + Top-K

O modelo binário externo e a lista de 1000 classes não são incluídos neste pacote.
Para reproduzir o teste, obtenha uma cópia compatível do MobileNetV2/ImageNet e uma lista
de labels cujos índices correspondam exatamente às 1000 saídas do modelo.

No teste realizado, uma imagem de Golden Retriever foi corretamente associada à classe
ImageNet correspondente, demonstrando o pipeline imagem → preprocessing → tensor → ONNX
→ softmax → Top-K.
