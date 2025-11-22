import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from collections import deque

# Detecta se tem GPU (CUDA) disponível. Se não, usa CPU.
# No seu WSL, provavelmente vai usar CPU a menos que tenha configurado drivers NVIDIA complexos.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class NeuralNetwork(nn.Module):
    """
    Aproximador de Função Não-Linear.
    Entrada: Estado (8 valores)
    Saída: Q-Values para cada ação (4 valores)
    """
    def __init__(self, state_size, action_size, hidden_size=64):
        super(NeuralNetwork, self).__init__()
        
        # Camada 1: Entrada (8) -> Oculta 1 (64)
        self.fc1 = nn.Linear(state_size, hidden_size)
        
        # Camada 2: Oculta 1 (64) -> Oculta 2 (64)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        
        # Camada 3: Oculta 2 (64) -> Saída (4)
        self.fc3 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        """
        Define o fluxo de dados (Forward Pass).
        """
        # Passa pela camada 1 e aplica ReLU (zera os negativos)
        x = F.relu(self.fc1(x))
        
        # Passa pela camada 2 e aplica ReLU
        x = F.relu(self.fc2(x))
        
        # Passa pela saída (sem ativação, pois queremos valores brutos de Q, que podem ser negativos)
        return self.fc3(x)

class ReplayBuffer:
    """Buffer de tamanho fixo para armazenar tuplas de experiência."""

    def __init__(self, action_size, buffer_size, batch_size):
        """
        Args:
            buffer_size (int): Tamanho máximo da memória (ex: 100.000). Se encher, apaga os antigos.
            batch_size (int): Quantas amostras treinar de cada vez (ex: 64).
        """
        self.action_size = action_size
        self.memory = deque(maxlen=buffer_size)  # deque remove itens antigos automaticamente
        self.batch_size = batch_size

    def add(self, state, action, reward, next_state, done):
        """Adiciona uma nova experiência na memória."""
        e = (state, action, reward, next_state, done)
        self.memory.append(e)
    
    def sample(self):
        """Sorteia aleatoriamente um lote (batch) de experiências."""
        experiences = random.sample(self.memory, k=self.batch_size)

        # Precisamos converter essa lista de tuplas em Tensores do PyTorch verticais
        # vstack empilha os vetores um em cima do outro
        states = torch.from_numpy(np.vstack([e[0] for e in experiences])).float().to(device)
        actions = torch.from_numpy(np.vstack([e[1] for e in experiences])).long().to(device)
        rewards = torch.from_numpy(np.vstack([e[2] for e in experiences])).float().to(device)
        next_states = torch.from_numpy(np.vstack([e[3] for e in experiences])).float().to(device)
        dones = torch.from_numpy(np.vstack([e[4] for e in experiences]).astype(np.uint8)).float().to(device)
        
        return (states, actions, rewards, next_states, dones)

    def __len__(self):
        """Retorna o tamanho atual da memória."""
        return len(self.memory)

# Hiperparâmetros recomendados para LunarLander
BUFFER_SIZE = int(1e5)  # Memória de 100.000 passos
BATCH_SIZE = 64         # Treina com 64 passos passados de cada vez
GAMMA = 0.99            # Fator de desconto
TAU = 1e-3              # Taxa de atualização suave da rede alvo (Soft Update)
LR = 5e-4               # Learning Rate (Taxa de aprendizado da rede)
UPDATE_EVERY = 4        # Só dispara o treino da rede a cada 4 passos (estabilidade)

class DQNAgent:
    def __init__(self, state_size, action_size, seed=0):
        self.state_size = state_size
        self.action_size = action_size
        self.seed = random.seed(seed)

        # --- As Redes Neurais (Aluno e Professor) ---
        # Rede Local (Policy): É a que treinamos ativamente.
        self.qnetwork_local = NeuralNetwork(state_size, action_size).to(device)
        # Rede Alvo (Target): É a cópia congelada para calcular o erro estável.
        self.qnetwork_target = NeuralNetwork(state_size, action_size).to(device)
        
        # Otimizador: Usamos Adam (o padrão da indústria para RL, melhor que SGD puro)
        self.optimizer = optim.Adam(self.qnetwork_local.parameters(), lr=LR)

        # Memória
        self.memory = ReplayBuffer(action_size, BUFFER_SIZE, BATCH_SIZE)
        
        # Contador para saber quando treinar
        self.t_step = 0
    
    def step(self, state, action, reward, next_state, done):
        """Salva a experiência e decide se é hora de aprender."""
        # 1. Salva na memória
        self.memory.add(state, action, reward, next_state, done)
        
        # 2. Verifica se é hora de treinar (a cada UPDATE_EVERY passos)
        self.t_step = (self.t_step + 1) % UPDATE_EVERY
        if self.t_step == 0:
            # Se tivermos amostras suficientes na memória, treinamos
            if len(self.memory) > BATCH_SIZE:
                experiences = self.memory.sample()
                self.learn(experiences, GAMMA)

    def act(self, state, eps=0.):
        """Retorna a ação para o estado dado (Epsilon-Greedy)."""
        
        # Transforma o estado (numpy array) em Tensor PyTorch
        # unsqueeze(0) adiciona uma dimensão de lote -> [1, 8] em vez de [8]
        # A rede espera um lote, mesmo que seja de tamanho 1.
        state = torch.from_numpy(state).float().unsqueeze(0).to(device)
        
        # Coloca a rede em modo de avaliação (desliga droput/batchnorm se houvesse)
        self.qnetwork_local.eval()
        
        # Desliga o cálculo de gradientes (não queremos treinar agora, só usar)
        with torch.no_grad():
            action_values = self.qnetwork_local(state)
        
        # Volta para modo de treino
        self.qnetwork_local.train()

        # Mecanismo Epsilon-Greedy (Igual ao Q-Learning)
        if random.random() > eps:
            # Exploitation: Pega o maior valor que a rede cuspiu
            return np.argmax(action_values.cpu().data.numpy())
        else:
            # Exploration: Aleatório
            return random.choice(np.arange(self.action_size))

    def learn(self, experiences, gamma):
        """
        Atualiza os pesos da rede local usando um lote de experiências.
        
        Args:
            experiences: Tupla (states, actions, rewards, next_states, dones) retornada pelo buffer
            gamma: Fator de desconto
        """
        states, actions, rewards, next_states, dones = experiences

        # --- 1. Calcular o ALVO (Target) usando a Rede Professor (Target Network) ---
        # A rede alvo avalia os próximos estados e nos diz qual o maior Q-value possível.
        # .detach() garante que não vamos calcular gradiente para a rede alvo (ela é fixa!)
        # .max(1)[0] pega o valor máximo ao longo das ações.
        # .unsqueeze(1) ajusta o formato da matriz para bater com o formato das rewards.
        Q_targets_next = self.qnetwork_target(next_states).detach().max(1)[0].unsqueeze(1)
        
        # Fórmula de Bellman: Q_target = R + gamma * Q_next
        # O termo (1 - dones) é crucial: Se done=1 (fim de jogo), o futuro é zerado.
        Q_targets = rewards + (gamma * Q_targets_next * (1 - dones))

        # --- 2. Calcular o ESPERADO (Expected) usando a Rede Aluno (Local Network) ---
        # A rede local faz uma previsão para o estado atual.
        # .gather(1, actions) seleciona apenas o Q-value da ação que nós realmente tomamos.
        Q_expected = self.qnetwork_local(states).gather(1, actions)

        # --- 3. Calcular a Perda (Loss) ---
        # Erro Quadrático Médio (MSE) entre o Alvo e a Previsão
        loss = F.mse_loss(Q_expected, Q_targets)

        # --- 4. Backpropagation (A Mágica do PyTorch) ---
        self.optimizer.zero_grad() # Limpa gradientes velhos
        loss.backward()            # Calcula os novos gradientes (Derivadas)
        self.optimizer.step()      # Atualiza os pesos da rede
        
        # --- 5. Atualizar a Rede Alvo Suavemente ---
        self.soft_update(self.qnetwork_local, self.qnetwork_target, TAU)                     

    def soft_update(self, local_model, target_model, tau):
        """
        Atualiza os parâmetros do modelo alvo suavemente:
        θ_target = τ*θ_local + (1 - τ)*θ_target
        """
        # Itera sobre os pesos (parâmetros) das duas redes simultaneamente
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            # Aplica a fórmula da média ponderada
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)