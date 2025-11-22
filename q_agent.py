import numpy as np
import random

class QLearningAgent:
    def __init__(self, state_shape, action_size, learning_rate=0.1, discount_factor=0.99, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01):
        """
        Inicializa o Agente Q-Learning.
        
        Args:
            state_shape: Tupla vinda do utils.py (10, 10, ...). Define o tamanho do mundo.
            action_size: Inteiro (4). Número de ações possíveis.
            learning_rate (alpha): Taxa de aprendizado.
            discount_factor (gamma): Fator de desconto futuro.
            epsilon: Probabilidade inicial de exploração.
        """
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay   # Add this line
        self.min_epsilon = min_epsilon
        self.action_size = action_size
        
        # A MEMÓRIA DO AGENTE (Q-Table)
        # Criamos uma matriz multidimensional de zeros.
        # Dimensões: [Dim1, Dim2, ..., Dim8, Ações]
        # Na prática: Q[idx_pos_x][idx_pos_y]...[acao] = Valor Esperado
        full_shape = state_shape + (action_size,) 
        self.q_table = np.zeros(full_shape)
        
        print(f"Agente Q-Learning inicializado.")
        print(f"Dimensão da Q-Table: {self.q_table.shape}")
        print(f"Número total de células na memória: {self.q_table.size}")

    def get_action(self, state_idx):
        """
        Escolhe a ação baseado na estratégia Epsilon-Greedy.
        """
        # Passo 1: Jogar moeda para decidir se explora ou usa conhecimento
        if np.random.rand() < self.epsilon:
            # Exploração: Escolhe ação aleatória
            return random.choice(range(self.action_size))
        else:
            # Exploitation: Escolhe a ação com maior valor na tabela (Argmax)
            # state_idx é a tupla (5, 3, 8...) que indica onde estamos na tabela
            return np.argmax(self.q_table[state_idx])

    def update(self, state_idx, action, reward, next_state_idx):
        """
        Atualiza a Q-Table usando a equação de Bellman (TD Learning).
        
        Args:
            state_idx: Tupla do estado atual (ex: (5, 2, ...))
            action: Ação tomada (int)
            reward: Recompensa recebida (float)
            next_state_idx: Tupla do próximo estado
        """
        
        # 1. Recuperar a Predição Atual (Q(s,a))
        # O que eu achava que ia acontecer antes de agir.
        current_q = self.q_table[state_idx][action]
        
        # 2. Calcular a Estimativa do Futuro (max Q(s', a'))
        # Olhamos para o próximo estado e pegamos o MELHOR valor possível entre todas as ações.
        # np.max varre todas as ações daquele estado e pega a maior.
        # É isso que faz o algoritmo buscar a otimalidade (Greedy).
        max_future_q = np.max(self.q_table[next_state_idx])
        
        # 3. Calcular o "Target" (O Alvo)
        # Target = Recompensa Imediata + (Fator de Desconto * Futuro)
        target = reward + (self.gamma * max_future_q)
        
        # 4. Calcular o Erro de Predição (TD Error)
        # O quão errada estava minha estimativa original?
        td_error = target - current_q
        
        # 5. Atualizar a Tabela
        # Nova Estimativa = Velha + (Taxa de Aprendizado * Erro)
        # Se alpha for 1.0, esquecemos totalmente o passado.
        # Se alpha for 0.1, ajustamos suavemente.
        new_q = current_q + (self.lr * td_error)
        
        self.q_table[state_idx][action] = new_q

    def decay_epsilon(self):
        """
        Reduz a taxa de exploração (epsilon) exponencialmente.
        Simula o processo de sair da 'curiosidade infantil' para a 'especialização adulta'.
        """
        # Multiplicamos o epsilon atual por um fator < 1 (ex: 0.995)
        # Isso cria uma curva que cai rápido no início e suave no final.
        self.epsilon = self.epsilon * self.epsilon_decay
        
        # O Grampo de Segurança (Safety Clamp):
        # Nunca deixe a exploração cair abaixo do mínimo (ex: 0.01 ou 1%).
        # Isso garante que o agente nunca pare totalmente de tentar novos caminhos.
        if self.epsilon < self.min_epsilon:
            self.epsilon = self.min_epsilon