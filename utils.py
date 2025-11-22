import numpy as np

# PARTE A: Definição da Resolução
# Essa tupla define o formato da nossa Q-Table.
# Variáveis 0 a 5 (Posição, Vel, Angulo): 10 níveis de precisão.
# Variáveis 6 e 7 (Pernas esq/dir): 2 níveis (0 ou 1 - Tocou ou não).
BUCKETS = (10, 10, 10, 10, 10, 10, 2, 2)

# PARTE B: Função de Mapeamento
def discretize_state(state, env_low, env_high):
    """
    Converte um estado contínuo (float) em uma tupla de índices inteiros.
    
    Args:
        state: Vetor atual do sensor (ex: [0.55, 0.12, ...])
        env_low: Limites mínimos teóricos de cada sensor.
        env_high: Limites máximos teóricos de cada sensor.
    """
    discretized = []
    
    for i in range(len(state)):
        # Lógica Matemática: Normalização
        # 1. Pegamos o valor atual e subtraímos o mínimo. (Shift para zero)
        # 2. Dividimos pelo range total (Max - Min). (Scale para 0.0 a 1.0)
        # Ex: Se range é [-1, 1] e valor é 0. Onde ele está? Bem no meio (0.5).
        range_width = (env_high[i] - env_low[i])
        
        # Proteção contra divisão por zero (boa prática de engenharia)
        if range_width == 0: 
            range_width = 1 
            
        scaling_factor = (state[i] - env_low[i]) / range_width
        
        # 3. Multiplicamos pelo número de baldes e arredondamos.
        # Ex: 0.5 * 10 baldes = Índice 5.
        new_obs = int(round((BUCKETS[i] - 1) * scaling_factor))
        
        # 4. Clamping (Grampo de Segurança)
        # Às vezes a física buga e manda um valor fora do limite (ex: 1.5 quando o max era 1.0).
        # Isso garante que o índice nunca estoure o tamanho da tabela.
        new_obs = min(BUCKETS[i] - 1, max(0, new_obs))
        
        discretized.append(new_obs)
        
    return tuple(discretized) # Retorna tupla para poder ser usada como índice de matriz