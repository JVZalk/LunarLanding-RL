````markdown
# Projeto Final de Aprendizado por Reforço - LunarLander

Este projeto compara a performance de algoritmos tabulares (Q-Learning) e Deep Reinforcement Learning (DQN) no ambiente `LunarLander-v3` do Gymnasium.

---

## Estrutura dos Arquivos

- `q_agent.py`: Implementação da classe do agente Q-Learning Tabular.
- `dqn_agent.py`: Implementação da Rede Neural e do agente DQN com Replay Buffer.
- `utils.py`: Funções auxiliares de discretização para o método tabular.
- `main.py`: Script principal para treinamento do Q-Learning.
- `main_dqn.py`: Script principal para treinamento do DQN.

---

## Como Executar

Recomenda-se o uso de um ambiente virtual (venv) com Python 3.10 ou superior para evitar conflitos de dependências.

### 1. Instalação das Dependências

```bash
pip install -r requirements.txt
````

---

### 2. Executando o Q-Learning (Baseline)

Este script treinará o agente tabular por 3000 episódios, demonstrando as limitações da discretização em ambientes contínuos.

Os vídeos dos resultados serão salvos automaticamente em:

```
./videos_qlearning
```

Para executar:

```bash
python main.py
```

---

### 3. Executando o DQN (Deep Q-Network)

Este script treinará a rede neural até que o ambiente seja resolvido (média móvel dos últimos 100 episódios maior que 200).

* O modelo treinado será salvo em:

```
checkpoint_dqn.pth
```

* Os vídeos da evolução do aprendizado serão salvos em:

```
./videos_dqn
```

Para executar:

```bash
python main_dqn.py
```

---

## Notas de Hardware

O treinamento do DQN foi otimizado para rodar em CPU (Intel i5 ou similar) e deve levar aproximadamente entre 40 e 60 minutos para convergir.

Caso haja uma GPU NVIDIA com CUDA corretamente configurado, o PyTorch utilizará aceleração automaticamente, reduzindo esse tempo.

```
```
