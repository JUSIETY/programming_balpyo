import numpy as np

def saveref_frame():
    t = np.arange(200) / 50 # 4초 동안 50프레임
    ref = np.stack([0.5 * np.sin(2 * np.pi * t),
    0.3 * np.cos(2 * np.pi * t)], axis=1)

    print(ref.shape)
    print(ref[0])
    print(ref[:, 0].max())
    print(ref)
    np.save("reference.npy", ref)
    print("it should be saved....")

def joint_reward(robot, ref, std=0.35):
    error_sq = np.mean((robot - ref) ** 2, axis = -1)
    return np.exp(-error_sq / std ** 2)

def joint_reward_check():
    ref = np.load("reference.npy")
    for wrong in [0.0, 0.1, 0.35, 1.0]:
        print(wrong, joint_reward(ref + wrong, ref).mean().round(3))

def play(W, steps=100):
    np.random.seed(0)
    env = Env(num_envs=32)
    obs = env.get_obs()
    total = 0
    for _ in range(steps):
        action = np.clip(obs @ W, -1, 1)
        obs, reward = env.step(action)
        total += reward.mean()
        print(_, reward.mean().round(3), round(total, 3))
    return total / steps

class Env:
    def __init__(self, num_envs):
        self.ref = np.load("reference.npy")
        self.n = num_envs
        self.dt = 1 / 50
        self.q = np.zeros((num_envs, 2))    # 관절각
        self.dq = np.zeros((num_envs, 2))   # 관절 속도
        self.frame = np.zeros(num_envs, dtype=int)
        self.reset(np.arange(num_envs))
    
    def get_obs(self):
        now = self.ref[self.frame]
        one = np.ones((self.n, 1))
        return np.concatenate([self.q - now, self.dq * 0.1, now, one], axis=1)
    def reset(self, ids):
        self.frame[ids] = np.random.randint(0, len(self.ref) - 1, len(ids))
        self.q[ids] = self.ref[self.frame[ids]]
        self.dq[ids] = 0

    def step(self, action):
        self.frame += 1 # 미리 1스탭 감
        target = self.ref[self.frame] + 0.5 * action

        for _ in range(4):
            torque = 60 * (target - self.q) - 6 * self.dq
            gravity = -15 * np.cos(self.q)
            self.dq += (torque + gravity) * self.dt / 4
            self.q += self.dq * self.dt / 4

        reward = joint_reward(self.q, self.ref[self.frame])
        fell = np.abs(self.q - self.ref[self.frame]).max(axis=1) > 1.0
        ended = self.frame >= len(self.ref) - 1
        self.reset(np.where(fell | ended)[0])
        return self.get_obs(), reward

if __name__ == "__main__":
    saveref_frame()

    env = Env(num_envs=100)
    total = 0
    for i in range(200):
        obs, reward = env.step(np.zeros((100, 2))) # 보정 x 
        total += reward.mean()

    print("obs : ", obs.shape)
    print("score : ", round(total / 200, 3))

    ##  train 
    rng = np.random.default_rng(1)
    W = np.zeros((7, 2))
    best = play(W)
    print("start", round(best, 3))

    for i in range(300):
        new_W = W + 0.1 * rng.normal(size=W.shape)
        score = play(new_W)
        if score > best:
            W, best - new_W, score
        if (i + 1) % 50 == 0:
            print(i+1, round(best, 3))