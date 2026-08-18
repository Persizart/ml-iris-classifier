# 🌸 Iris ML Classifier

Projeto simples de Machine Learning em Python para classificar flores do dataset **Iris**.

O modelo utiliza **Regressão Logística** com `scikit-learn`.

## Objetivo

A partir de quatro medidas de uma flor:

- comprimento da sépala;
- largura da sépala;
- comprimento da pétala;
- largura da pétala;

o modelo prevê uma das três espécies:

- `setosa`
- `versicolor`
- `virginica`

## Tecnologias

- Python
- scikit-learn
- joblib

## Estrutura

```text
ml-iris-classifier/
├── train.py
├── predict.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Como rodar

Clone o repositório:

```bash
git clone https://github.com/SEU-USUARIO/ml-iris-classifier.git
cd ml-iris-classifier
```

Crie um ambiente virtual:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Treine o modelo:

```bash
python train.py
```

O script mostra a acurácia e salva o modelo treinado em `model.joblib`.

## Fazer uma previsão

Depois de treinar:

```bash
python predict.py \
  --sepal-length 5.1 \
  --sepal-width 3.5 \
  --petal-length 1.4 \
  --petal-width 0.2
```

Exemplo de saída:

```text
Classe prevista: setosa

Probabilidades:
- setosa: 97.84%
- versicolor: 2.19%
- virginica: 0.00%
```

## Fluxo do projeto

```text
Dataset Iris
    ↓
Separação treino/teste
    ↓
Treinamento
    ↓
Avaliação
    ↓
Salvamento do modelo
    ↓
Predição com novos dados
```

## Próximos passos

Algumas ideias para evoluir o projeto:

- adicionar uma API com FastAPI;
- criar uma interface com Streamlit;
- comparar diferentes algoritmos;
- adicionar testes automatizados;
- publicar o modelo em algum serviço de cloud.

## Licença

Projeto livre para estudo e portfólio.
