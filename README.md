# image-classifier-starter (Classificacao de Imagens com PyTorch)

Projeto base para classificacao de imagens com PyTorch usando transferencia de aprendizado (ResNet18). O fluxo e simples: prepare o dataset, treine, avalie e rode inferencia.

**Objetivo**
Treinar um classificador supervisionado com imagens organizadas por classe em `data/raw/<classe>/*.jpg|jpeg|png|webp`.

**Estrutura de dados**
Exemplo de organizacao:

```
data/
  raw/
    gatos/
      img1.jpg
      img2.png
    cachorros/
      img3.jpeg
      img4.webp
```

O script `prepare_data` varre `data/raw`, cria `label_map.json` e `splits.csv` em `data/artifacts` com splits estratificados 80/10/10 (train/val/test).

**Como rodar**
Comandos (execute manualmente):

```bash
python -m venv .venv
```

Ativacao do ambiente:

Windows:
```bash
.venv\\Scripts\\activate
```

Linux:
```bash
source .venv/bin/activate
```

Instalar dependencias:
```bash
pip install -r requirements.txt
```

Preparar dados:
```bash
python -m src.data.prepare_data
```

Treinar:
```bash
python -m src.torch_impl.train --epochs 10
```

Avaliar:
```bash
python -m src.torch_impl.eval
```

Inferir:
```bash
python -m src.torch_impl.predict --input data/raw --topk 3
```

**Troubleshooting**
- Erro de CUDA ou sem GPU: o codigo detecta automaticamente e usa CPU.
- Dataset desbalanceado: aumente dados nas classes minoritarias ou use tecnicas de balanceamento.
- Imagens corrompidas/formatos invalidos: rode `prepare_data` e verifique mensagens de erro; remova imagens problemáticas.

**Proximos passos**
- Adicionar MLflow para tracking de experimentos.
- Adicionar FastAPI para servir o modelo.
- Exportar o modelo para ONNX.

**Observacao**
- `models/best.pt` e `reports/metrics.json` sao gerados pelos scripts e podem ser sobrescritos.

**Documentacao**
Veja `docs/README.md` para detalhes de uso e boas praticas.
