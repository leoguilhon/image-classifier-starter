# Documentacao - image-classifier-starter

## Visao geral
Projeto base para classificacao de imagens (gato/cachorro ou outras classes) com PyTorch e transferencia de aprendizado (ResNet18).

## Requisitos
- Python 3.10+
- Ambiente virtual recomendado

## Instalacao
```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Linux:
```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Estrutura de dados
Coloque as imagens em subpastas por classe:
```
data/raw/
  gatos/
    img1.jpg
  cachorros/
    img2.jpg
```

Extensoes aceitas: `.jpg`, `.jpeg`, `.png`, `.webp`.

## Preparar dados
Gera `splits.csv` e `label_map.json`:
```bash
python -m src.data.prepare_data
```

## Treinar
```bash
python -m src.torch_impl.train --epochs 10 --batch-size 32
```

Parametros principais:
- `--epochs`
- `--batch-size`
- `--lr`
- `--img-size`

## Avaliar
```bash
python -m src.torch_impl.eval
```

Gera `reports/metrics.json` com acuracia, matriz de confusao e metricas por classe.

## Inferencia
Arquivo:
```bash
python -m src.torch_impl.predict --input "caminho/para/imagem.jpg" --topk 3
```

Pasta (recursivo):
```bash
python -m src.torch_impl.predict --input data/inference --topk 3
```

Salvar JSON:
```bash
python -m src.torch_impl.predict --input data/inference --topk 3 --out reports/pred.json
```

## Adicionar nova classe
1. Crie a pasta da classe em `data/raw/<classe>`.
2. Adicione imagens.
3. Rode `python -m src.data.prepare_data`.
4. Treine novamente.

## Dicas de qualidade
- Evite imagens muito grandes (podem falhar no Pillow).
- Prefira fotos com o objeto central e pouco ruido.
- Balanceie o numero de imagens por classe.

## Troubleshooting
- **Sem GPU / CUDA**: o codigo usa CPU automaticamente.
- **Erro de imagem corrompida**: remova a imagem da pasta `data/raw`.
- **WebP nao abre**: verifique suporte do Pillow (features.check('webp')).
