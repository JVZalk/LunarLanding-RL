import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo

# Importando nossas criações (Módulos)
from q_agent import QLearningAgent
from utils import discretize_state, BUCKETS

# --- 1. Configuração do Experimento ---
EPISODES = 3000        # Quantas vezes vamos tentar pousar
MAX_STEPS = 500        # Se não pousar em 500 frames, cancela (evita loops infinitos)
SAVE_VIDEO_EVERY = 100 # Grava vídeo a cada 100 episódios

# Limites de Engenharia para a Discretização
# Baseados na documentação do Box2D/LunarLander
# [PosX, PosY, VelX, VelY, Angulo, VelAng, Perna1, Perna2]
ENV_LOW =  [-2.5, -2.5, -10.0, -10.0, -6.2831855, -10.0, -0.0, -0.0]
ENV_HIGH = [ 2.5,  2.5,  10.0,  10.0,  6.2831855,  10.0,  1.0,  1.0]

def main():
    # --- 2. Inicialização do Ambiente ---
    # render_mode="rgb_array" é necessário para o RecordVideo funcionar sem abrir janela
    env = gym.make("LunarLander-v3", render_mode="rgb_array")
    
    # Configura o gravador de vídeo (Salva na pasta 'videos_qlearning')
    env = RecordVideo(
        env, 
        video_folder="./videos_qlearning", 
        episode_trigger=lambda x: x % SAVE_VIDEO_EVERY == 0,
        name_prefix="q-learning"
    )

    # --- 3. Inicialização do Agente ---
    # Action space.n = 4 (Não fazer nada, Motor Esq, Motor Princ, Motor Dir)
    agent = QLearningAgent(
        state_shape=BUCKETS, 
        action_size=env.action_space.n,
        learning_rate=0.1,
        epsilon=1.0
    )

    print("Iniciando Treinamento...")

    # --- 4. Loop Principal (Episódios) ---
    for episode in range(EPISODES):
        
        # Reset do ambiente para o estado inicial (foguete no topo)
        raw_state, _ = env.reset()
        
        # O Agente "coloca os óculos" (Converte contínuo -> discreto)
        state = discretize_state(raw_state, ENV_LOW, ENV_HIGH)
        
        total_reward = 0
        done = False
        
        # --- 5. Loop de Interação (Passo a Passo) ---
        for step in range(MAX_STEPS):
            
            # A. Agente Escolhe Ação
            action = agent.get_action(state)
            
            # B. Ambiente Responde (Física)
            # next_raw_state: Nova posição/velocidade real
            # reward: Pontos ganhos/perdidos
            # terminated: Pousou ou bateu (Fim natural)
            # truncated: Estourou o tempo limite (Fim forçado)
            next_raw_state, reward, terminated, truncated, _ = env.step(action)
            
            done = terminated or truncated
            
            # C. Discretiza o Novo Estado
            next_state = discretize_state(next_raw_state, ENV_LOW, ENV_HIGH)
            
            # D. Agente Aprende (O pulo do gato!)
            agent.update(state, action, reward, next_state)
            
            # E. Avança o tempo (O futuro vira o presente)
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # Fim do Episódio: Agente reflete e fica menos aleatório
        agent.decay_epsilon()
        
        # Log de Progresso
        if episode % 50 == 0:
            print(f"Episódio: {episode} | Recompensa: {total_reward:.2f} | Epsilon: {agent.epsilon:.2f}")

    print("Treinamento Finalizado.")
    env.close()

if __name__ == "__main__":
    main()