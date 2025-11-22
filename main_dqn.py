import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
import torch
from collections import deque

# Importa nosso agente neural
from dqn_agent import DQNAgent

def main():
    # Configurações
    n_episodes = 2000
    max_t = 1000
    eps_start = 1.0
    eps_end = 0.01
    eps_decay = 0.995
    
    # Cria ambiente (Nota: render_mode="rgb_array" é mais rápido para treinar no i5)
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    
    # Gravador de Vídeo
    env = RecordVideo(
        env, 
        video_folder="./videos_dqn", 
        episode_trigger=lambda x: x % 50 == 0, # Grava a cada 50
        name_prefix="dqn-agent"
    )
    
    state_size = 8
    action_size = 4
    agent = DQNAgent(state_size, action_size, seed=0)
    
    scores = []                        # Lista para plotar gráfico depois
    scores_window = deque(maxlen=100)  # Últimos 100 scores para média móvel
    eps = eps_start                    # Inicializa epsilon
    
    print(f"Treinando em: {agent.qnetwork_local.fc1.weight.device}") # Confirma se é CPU ou GPU

    for i_episode in range(1, n_episodes + 1):
        state, _ = env.reset()
        score = 0
        
        for t in range(max_t):
            # 1. Escolhe ação (Rede Neural)
            action = agent.act(state, eps)
            
            # 2. Executa no ambiente
            next_state, reward, done, truncated, _ = env.step(action)
            
            # 3. O Agente aprende (Salva no buffer e treina a rede se for hora)
            agent.step(state, action, reward, next_state, done or truncated)
            
            state = next_state
            score += reward
            
            if done or truncated:
                break 
        
        # Atualiza listas e epsilon
        scores_window.append(score)
        scores.append(score)
        eps = max(eps_end, eps_decay * eps)
        
        # Prints bonitos no terminal
        print(f'\rEpisódio {i_episode}\tMédia (100 ult): {np.mean(scores_window):.2f}\tEpsilon: {eps:.2f}', end="")
        
        if i_episode % 100 == 0:
            print(f'\rEpisódio {i_episode}\tMédia (100 ult): {np.mean(scores_window):.2f}\tEpsilon: {eps:.2f}')
        
        # Critério de Vitória: Média de 200 pontos
        if np.mean(scores_window) >= 200.0:
            print(f'\nAmbiente resolvido em {i_episode} episódios!\tMédia: {np.mean(scores_window):.2f}')
            # Salva os pesos da rede inteligente
            torch.save(agent.qnetwork_local.state_dict(), 'checkpoint_dqn.pth')
            break
            
    env.close()

if __name__ == "__main__":
    main()