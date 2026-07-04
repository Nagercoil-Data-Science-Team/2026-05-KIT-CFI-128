import os
import numpy as np
from scipy.io import loadmat

import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib.pyplot as plt

# =========================================================
# PLOT SETTINGS
# =========================================================

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 18
plt.rcParams['font.weight'] = 'bold'

# =========================================================
# STEP 1 — DATASET PATH
# =========================================================

dataset_folder = r"o1_60_downloaded"

# =========================================================
# STEP 2 — STORAGE DICTIONARY
# =========================================================

deepmimo_data = {

    'aoa_az': [],
    'aod_az': [],
    'delay': [],
    'phase': [],
    'power': []

}

# =========================================================
# STEP 3 — LOAD MAT FILES
# =========================================================

print("=" * 60)
print("LOADING DEEPMIMO DATASET")
print("=" * 60)

all_files = [

    f for f in os.listdir(dataset_folder)
    if f.endswith('.mat')

]

print(f"Total MAT Files : {len(all_files)}")

for idx, file_name in enumerate(all_files):

    file_path = os.path.join(
        dataset_folder,
        file_name
    )

    try:

        mat_data = loadmat(file_path)

        clean_data = {

            k: v for k, v in mat_data.items()
            if not k.startswith('__')

        }

        for key in deepmimo_data.keys():

            if key in clean_data:

                value = clean_data[key]

                value = np.nan_to_num(value)

                if value.ndim == 2:

                    deepmimo_data[key].append(value)

        print(f"[{idx+1}/{len(all_files)}] Loaded : {file_name}")

    except Exception as e:

        print(f"ERROR loading {file_name}: {e}")

# =========================================================
# STEP 4 — COMBINE DATA
# =========================================================

print("\n" + "=" * 60)
print("COMBINING DATA")
print("=" * 60)

combined_data = {}

for key in deepmimo_data.keys():

    arrays = deepmimo_data[key]

    valid_arrays = []

    for arr in arrays:

        if arr.size > 0:

            valid_arrays.append(arr)

    max_cols = max(
        arr.shape[1]
        for arr in valid_arrays
    )

    padded_arrays = []

    for arr in valid_arrays:

        rows, cols = arr.shape

        padded = np.zeros((rows, max_cols))

        padded[:, :cols] = arr

        padded_arrays.append(padded)

    combined = np.vstack(padded_arrays)

    combined_data[key] = combined

    print(f"{key} Shape : {combined.shape}")

# =========================================================
# STEP 5 — LOAD PARAMETERS
# =========================================================

aoa = combined_data['aoa_az']

aod = combined_data['aod_az']

delay = combined_data['delay']

phase_deg = combined_data['phase']

power_db = combined_data['power']

# =========================================================
# STEP 6 — DATASET REDUCTION
# =========================================================

print("\n" + "=" * 60)
print("DATASET REDUCTION")
print("=" * 60)

TARGET_USERS = 50000

TOP_PATHS = 5

TARGET_ANTENNAS = 64

num_users = min(
    TARGET_USERS,
    aoa.shape[0]
)

aoa = aoa[:num_users]

aod = aod[:num_users]

delay = delay[:num_users]

phase_deg = phase_deg[:num_users]

power_db = power_db[:num_users]

print(f"Selected Users : {num_users}")

print(f"Top Paths      : {TOP_PATHS}")

print(f"BS Antennas    : {TARGET_ANTENNAS}")

# =========================================================
# STEP 7 — STRONGEST PATH SELECTION
# =========================================================

print("\nSelecting Strongest Paths...")

aoa_top = np.zeros((num_users, TOP_PATHS))

aod_top = np.zeros((num_users, TOP_PATHS))

delay_top = np.zeros((num_users, TOP_PATHS))

phase_top = np.zeros((num_users, TOP_PATHS))

power_top = np.zeros((num_users, TOP_PATHS))

for user in range(num_users):

    user_power = power_db[user]

    user_delay = delay[user]

    valid_mask = user_power < 0

    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) == 0:

        continue

    valid_power = user_power[valid_indices]

    valid_delay = user_delay[valid_indices]

    score = valid_power - (
        valid_delay * 1e9
    )

    sorted_idx = np.argsort(score)[::-1]

    top_idx = sorted_idx[:TOP_PATHS]

    selected_idx = valid_indices[top_idx]

    aoa_top[user, :len(selected_idx)] = \
        aoa[user, selected_idx]

    aod_top[user, :len(selected_idx)] = \
        aod[user, selected_idx]

    delay_top[user, :len(selected_idx)] = \
        delay[user, selected_idx]

    phase_top[user, :len(selected_idx)] = \
        phase_deg[user, selected_idx]

    power_top[user, :len(selected_idx)] = \
        power_db[user, selected_idx]

    if user % 5000 == 0:

        print(f"Processed Users : {user}/{num_users}")

# =========================================================
# STEP 8 — CSI GENERATION
# =========================================================

print("\n" + "=" * 60)
print("CSI GENERATION")
print("=" * 60)

Nt = TARGET_ANTENNAS

d = 0.5

power_linear = 10 ** (power_top / 10)

phase_rad = np.deg2rad(phase_top)

def steering_vector(angle_deg, N):

    angle_rad = np.deg2rad(angle_deg)

    n = np.arange(N)

    vec = np.exp(

        1j
        * 2
        * np.pi
        * d
        * n
        * np.sin(angle_rad)

    )

    vec = vec / np.sqrt(N)

    return vec.astype(np.complex64)

H = np.zeros(
    (num_users, Nt),
    dtype=np.complex64
)

for user in range(num_users):

    h_user = np.zeros(
        Nt,
        dtype=np.complex64
    )

    for l in range(TOP_PATHS):

        if power_linear[user, l] <= 0:

            continue

        psi = aod_top[user, l]

        P_l = power_linear[user, l]

        phi_l = phase_rad[user, l]

        at = steering_vector(psi, Nt)

        alpha = np.sqrt(P_l) * np.exp(1j * phi_l)

        h_user += alpha * at

    H[user, :] = h_user

    if user % 5000 == 0:

        print(f"CSI Generated : {user}/{num_users}")

print("\nCSI Shape:")
print(H.shape)

# =========================================================
# STEP 9 — CHANNEL GAIN
# =========================================================

print("\n" + "=" * 60)
print("CHANNEL GAIN")
print("=" * 60)

channel_gain = np.abs(H) ** 2

avg_channel_gain = np.mean(
    channel_gain,
    axis=1
)

print("Channel Gain Shape:")
print(channel_gain.shape)

# =========================================================
# STEP 10 — SINR COMPUTATION
# =========================================================

print("\n" + "=" * 60)
print("SINR COMPUTATION")
print("=" * 60)

B = 100e6

noise_density_dbm = -174

noise_figure_db = 7

noise_power_dbm = (

    noise_density_dbm
    + 10*np.log10(B)
    + noise_figure_db

)

noise_power = 10 ** (
    (noise_power_dbm - 30) / 10
)

tx_power_dbm = 30

tx_power = 10 ** (
    (tx_power_dbm - 30) / 10
)

signal_power = tx_power * avg_channel_gain

interference_factor = 0.05

interference_power = (
    interference_factor * signal_power
)

SINR = signal_power / (
    interference_power + noise_power
)

SINR_dB = 10 * np.log10(SINR + 1e-12)

print("SINR Shape:")
print(SINR.shape)

# =========================================================
# STEP 11 — THROUGHPUT
# =========================================================

print("\n" + "=" * 60)
print("THROUGHPUT COMPUTATION")
print("=" * 60)

throughput = B * np.log2(1 + SINR)

throughput_mbps = throughput / 1e6

spectral_efficiency = throughput / B

energy_efficiency = throughput / tx_power

print("Throughput Shape:")
print(throughput_mbps.shape)

# =========================================================
# STEP 12 — MASSIVE MIMO MODELING
# =========================================================

print("\n" + "=" * 60)
print("MASSIVE MIMO MODELING")
print("=" * 60)

NUM_BS_ANTENNAS = 256

NUM_PRBS = 50

MAX_USERS_PER_PRB = 4

repeat_factor = int(
    np.ceil(NUM_BS_ANTENNAS / Nt)
)

H_256 = np.tile(H, (1, repeat_factor))

H_256 = H_256[:, :NUM_BS_ANTENNAS]

print("Expanded CSI Shape:")
print(H_256.shape)

# =========================================================
# STEP 13 — MRT BEAMFORMING
# =========================================================

print("\nGenerating MRT Beamforming...")

beamforming_weights = np.zeros(
    H_256.shape,
    dtype=np.complex64
)

for user in range(num_users):

    hk = H_256[user]

    norm_h = np.linalg.norm(hk)

    if norm_h > 0:

        wk = hk / norm_h

    else:

        wk = np.zeros_like(hk)

    beamforming_weights[user] = wk

# =========================================================
# STEP 14 — EFFECTIVE CHANNEL
# =========================================================

effective_channel = np.zeros(
    num_users
)

for user in range(num_users):

    hk = H_256[user]

    wk = beamforming_weights[user]

    effective_channel[user] = (
        np.abs(np.vdot(hk, wk)) ** 2
    )

# =========================================================
# STEP 15 — PRB ALLOCATION
# =========================================================

prb_allocation = np.zeros(
    num_users,
    dtype=np.int32
)

users_per_prb = np.zeros(
    NUM_PRBS,
    dtype=np.int32
)

for user in range(num_users):

    prb = np.argmin(users_per_prb)

    prb_allocation[user] = prb

    users_per_prb[prb] += 1

# =========================================================
# STEP 16 — SPATIAL LAYERS
# =========================================================

spatial_layers = np.zeros(
    num_users,
    dtype=np.int32
)

for prb in range(NUM_PRBS):

    prb_users = np.where(
        prb_allocation == prb
    )[0]

    for idx, user in enumerate(prb_users):

        spatial_layers[user] = (
            idx % MAX_USERS_PER_PRB
        )

# =========================================================
# STEP 17 — BEAMFORMED SINR
# =========================================================

signal_power_bf = (
    tx_power * effective_channel
)

interference_power_bf = (
    0.01 * signal_power_bf
)

SINR_bf = signal_power_bf / (
    interference_power_bf + noise_power
)

SINR_bf_dB = 10 * np.log10(
    SINR_bf + 1e-12
)

# =========================================================
# STEP 18 — BEAMFORMED THROUGHPUT
# =========================================================

throughput_bf = (
    B * np.log2(1 + SINR_bf)
)

throughput_bf_mbps = (
    throughput_bf / 1e6
)

spectral_efficiency_bf = (
    throughput_bf / B
)

energy_efficiency_bf = (
    throughput_bf / tx_power
)

# =========================================================
# STEP 19 — D3QN RL SETUP
# =========================================================

print("\n" + "=" * 60)
print("DYNAMIC D3QN RESOURCE ALLOCATION")
print("=" * 60)

RL_USERS = 5000

sinr_input = SINR_bf_dB[:RL_USERS]

throughput_input = throughput_bf_mbps[:RL_USERS]

se_input = spectral_efficiency_bf[:RL_USERS]

prb_input = prb_allocation[:RL_USERS]

layer_input = spatial_layers[:RL_USERS]

channel_input = effective_channel[:RL_USERS]

state_space = np.column_stack([

    sinr_input,
    throughput_input,
    se_input,
    prb_input,
    layer_input,
    channel_input

])

state_mean = np.mean(state_space, axis=0)

state_std = np.std(state_space, axis=0) + 1e-12

state_space = (
    state_space - state_mean
) / state_std

NUM_ACTIONS = 5

# =========================================================
# REWARD FUNCTION
# =========================================================

def compute_reward(
    throughput,
    se,
    power,
    interference,
    fairness
):

    reward = (

        1.0 * np.tanh(throughput / 100)

        + 0.5 * np.tanh(se)

        + 0.5 * fairness

        - 0.2 * power

        - 0.3 * interference

    )

    return reward

# =========================================================
# REPLAY BUFFER
# =========================================================

class ReplayBuffer:

    def __init__(self, capacity):

        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        self.buffer.append(
            (
                state,
                action,
                reward,
                next_state,
                done
            )
        )

    def sample(self, batch_size):

        batch = random.sample(
            self.buffer,
            batch_size
        )

        state, action, reward, next_state, done = map(
            np.array,
            zip(*batch)
        )

        return (
            state,
            action,
            reward,
            next_state,
            done
        )

    def __len__(self):

        return len(self.buffer)

# =========================================================
# D3QN MODEL
# =========================================================

class DuelingDQN(nn.Module):

    def __init__(
        self,
        input_dim,
        output_dim
    ):

        super(DuelingDQN, self).__init__()

        self.feature = nn.Sequential(

            nn.Linear(input_dim, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU()

        )

        self.value_stream = nn.Sequential(

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)

        )

        self.advantage_stream = nn.Sequential(

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, output_dim)

        )

    def forward(self, x):

        features = self.feature(x)

        values = self.value_stream(features)

        advantages = self.advantage_stream(features)

        qvals = values + (
            advantages - advantages.mean()
        )

        return qvals

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

STATE_DIM = state_space.shape[1]

# =========================================================
# CPO — COYOTE OPTIMIZATION ALGORITHM
# =========================================================
#
# Mathematical formulation:
#
#   Each coyote c_i is a candidate hyperparameter vector:
#   c_i = [LR, GAMMA, EPSILON_DECAY, BATCH_SIZE_IDX]
#
#   Pack social tendency (cultural mean):
#   O_pack = mean(c_1, c_2, ..., c_Nc)
#
#   Delta updates:
#   delta1 = O_pack - c_i         (social attraction)
#   delta2 = c_alpha - c_i        (alpha influence)
#
#   New candidate:
#   c_i_new = c_i
#             + r1 * delta1
#             + r2 * delta2
#
#   where r1, r2 ~ U(0,1)
#
#   Cub generation (random exploration):
#   c_cub[d] = LB[d] + rand * (UB[d] - LB[d])
#
#   Replacement:
#   If fitness(c_cub) > fitness(c_worst) → replace
#   If fitness(c_i_new) > fitness(c_i)  → update
#
# =========================================================

print("\n" + "=" * 60)
print("CPO — COYOTE OPTIMIZATION FOR HYPERPARAMETERS")
print("=" * 60)

# ---------------------------------------------------------
# SEARCH SPACE BOUNDS
# ---------------------------------------------------------
#
# Dimension 0 : LR            [0.0001, 0.005]
# Dimension 1 : GAMMA         [0.90,   0.999]
# Dimension 2 : EPSILON_DECAY [0.80,   0.99]
# Dimension 3 : BATCH_SIZE    index → [32, 64, 128, 256]
#

CPO_DIM = 4

CPO_LB = np.array([0.0001, 0.90,  0.80, 0.0])
CPO_UB = np.array([0.0050, 0.999, 0.99, 3.0])

BATCH_OPTIONS = [32, 64, 128, 256]

# ---------------------------------------------------------
# CPO SETTINGS
# ---------------------------------------------------------

CPO_PACK_SIZE  = 10    # number of coyotes per pack
CPO_YEARS      = 5     # number of CPO generations
CPO_EVAL_STEPS = 500   # short rollout steps per fitness eval

# ---------------------------------------------------------
# PROBABILITY OF CUB BIRTH
#
#   P_a = 0.005 + (1/Nc)^2   (standard CPO formula)
# ---------------------------------------------------------

P_A = 0.005 + (1.0 / CPO_PACK_SIZE) ** 2

# =========================================================
# CPO HELPER — DECODE CANDIDATE
# =========================================================

def decode_candidate(c):
    """
    Convert raw coyote vector to usable hyperparameters.

    Returns
    -------
    lr            : float
    gamma         : float
    epsilon_decay : float
    batch_size    : int
    """

    lr = float(
        np.clip(c[0], CPO_LB[0], CPO_UB[0])
    )

    gamma = float(
        np.clip(c[1], CPO_LB[1], CPO_UB[1])
    )

    epsilon_decay = float(
        np.clip(c[2], CPO_LB[2], CPO_UB[2])
    )

    batch_idx = int(
        np.clip(round(c[3]), 0, 3)
    )

    batch_size = BATCH_OPTIONS[batch_idx]

    return lr, gamma, epsilon_decay, batch_size

# =========================================================
# CPO FITNESS FUNCTION
#
#   Runs a short D3QN rollout and returns the
#   cumulative average reward as the fitness score.
#
#   Higher fitness → better hyperparameter candidate.
# =========================================================

def cpo_fitness(c):
    """
    Evaluate a coyote candidate c via a short RL rollout.

    Parameters
    ----------
    c : np.ndarray, shape (CPO_DIM,)

    Returns
    -------
    fitness : float
        Mean reward over CPO_EVAL_STEPS transitions.
    """

    lr, gamma, epsilon_decay, batch_size = \
        decode_candidate(c)

    # Build fresh networks

    net_policy = DuelingDQN(
        STATE_DIM,
        NUM_ACTIONS
    ).to(device)

    net_target = DuelingDQN(
        STATE_DIM,
        NUM_ACTIONS
    ).to(device)

    net_target.load_state_dict(
        net_policy.state_dict()
    )

    opt = optim.Adam(
        net_policy.parameters(),
        lr=lr
    )

    crit = nn.MSELoss()

    buf = ReplayBuffer(2000)

    eps = 1.0

    total_reward = 0.0

    steps_done = 0

    # Short fading / traffic environment

    fading_eval = np.random.rayleigh(
        scale=1.0,
        size=RL_USERS
    )

    traffic_eval = np.random.uniform(
        0.5, 1.5, RL_USERS
    )

    interference_eval = np.random.uniform(
        0.01, 0.2, RL_USERS
    )

    throughput_eval = (
        throughput_input * fading_eval * traffic_eval
    )

    se_eval = se_input * fading_eval

    # Rollout

    for idx in range(
        min(CPO_EVAL_STEPS, RL_USERS - 1)
    ):

        state     = state_space[idx]
        next_state = state_space[idx + 1]

        # ε-greedy action

        if random.random() < eps:

            action = random.randint(0, NUM_ACTIONS - 1)

        else:

            with torch.no_grad():

                st = torch.FloatTensor(
                    state
                ).unsqueeze(0).to(device)

                action = torch.argmax(
                    net_policy(st)
                ).item()

        # Reward computation

        power        = (action + 1) * 0.2
        throughput_s = throughput_eval[idx]
        se_s         = se_eval[idx]
        interference = interference_eval[idx]

        fairness_s = (
            np.sum(throughput_eval) ** 2
        ) / (
            RL_USERS
            * np.sum(throughput_eval ** 2)
        )

        reward = compute_reward(
            throughput_s,
            se_s,
            power,
            interference,
            fairness_s
        )

        buf.push(state, action, reward, next_state, False)

        total_reward += reward
        steps_done   += 1

        # Mini-batch update

        if len(buf) >= batch_size:

            sb, ab, rb, nsb, db = buf.sample(batch_size)

            sb  = torch.FloatTensor(sb).to(device)
            ab  = torch.LongTensor(ab).to(device)
            rb  = torch.FloatTensor(rb).to(device)
            nsb = torch.FloatTensor(nsb).to(device)
            db  = torch.FloatTensor(db).to(device)

            cur_q = net_policy(sb).gather(
                1, ab.unsqueeze(1)
            ).squeeze(1)

            next_a = net_policy(nsb).argmax(1)

            nxt_q = net_target(nsb).gather(
                1, next_a.unsqueeze(1)
            ).squeeze(1)

            tgt_q = rb + gamma * nxt_q * (1 - db)

            loss = crit(cur_q, tgt_q.detach())

            opt.zero_grad()
            loss.backward()
            opt.step()

        eps = max(0.05, eps * epsilon_decay)

    fitness = total_reward / max(steps_done, 1)

    return fitness

# =========================================================
# CPO INITIALISATION
#
#   Uniformly sample initial pack positions:
#   c_i[d] ~ U(LB[d], UB[d])
# =========================================================

coyotes = np.random.uniform(
    CPO_LB,
    CPO_UB,
    size=(CPO_PACK_SIZE, CPO_DIM)
)

# Evaluate initial fitness

print("\nEvaluating Initial Coyote Population...")

fitness_scores = np.array([
    cpo_fitness(coyotes[i])
    for i in range(CPO_PACK_SIZE)
])

for i in range(CPO_PACK_SIZE):

    lr_i, gm_i, ed_i, bs_i = decode_candidate(coyotes[i])

    print(
        f"  Coyote {i+1:02d} | "
        f"LR={lr_i:.5f} | "
        f"Gamma={gm_i:.4f} | "
        f"EpsDecay={ed_i:.4f} | "
        f"Batch={bs_i:3d} | "
        f"Fitness={fitness_scores[i]:.6f}"
    )

# ---------------------------------------------------------
# CPO GENERATION LOOP
# ---------------------------------------------------------

best_fitness_per_year = []

print("\nRunning CPO Generations...")

for year in range(CPO_YEARS):

    print(f"\n  --- CPO Year {year+1}/{CPO_YEARS} ---")

    # -------------------------------------------------
    # ALPHA = coyote with highest fitness in the pack
    # -------------------------------------------------

    alpha_idx = np.argmax(fitness_scores)

    c_alpha   = coyotes[alpha_idx].copy()

    # -------------------------------------------------
    # PACK SOCIAL TENDENCY (cultural mean)
    #
    #   O_pack = (1/Nc) * sum_i(c_i)
    # -------------------------------------------------

    O_pack = np.mean(coyotes, axis=0)

    # -------------------------------------------------
    # UPDATE EACH COYOTE
    #
    #   delta1  = O_pack - c_i
    #   delta2  = c_alpha - c_i
    #   r1, r2 ~ U(0,1)
    #
    #   c_i_new = c_i + r1*delta1 + r2*delta2
    # -------------------------------------------------

    for i in range(CPO_PACK_SIZE):

        r1 = np.random.uniform(0, 1, CPO_DIM)
        r2 = np.random.uniform(0, 1, CPO_DIM)

        delta1 = O_pack   - coyotes[i]
        delta2 = c_alpha  - coyotes[i]

        c_new = (
            coyotes[i]
            + r1 * delta1
            + r2 * delta2
        )

        # Clip to bounds

        c_new = np.clip(c_new, CPO_LB, CPO_UB)

        # Evaluate new candidate

        f_new = cpo_fitness(c_new)

        # Greedy acceptance

        if f_new > fitness_scores[i]:

            coyotes[i]       = c_new
            fitness_scores[i] = f_new

    # -------------------------------------------------
    # CUB GENERATION
    #
    #   With probability P_A, generate a random cub:
    #   c_cub[d] = LB[d] + rand * (UB[d] - LB[d])
    #
    #   Replace worst coyote if cub is fitter.
    # -------------------------------------------------

    if np.random.rand() < P_A:

        c_cub = CPO_LB + np.random.rand(CPO_DIM) * (
            CPO_UB - CPO_LB
        )

        f_cub = cpo_fitness(c_cub)

        worst_idx = np.argmin(fitness_scores)

        if f_cub > fitness_scores[worst_idx]:

            coyotes[worst_idx]       = c_cub
            fitness_scores[worst_idx] = f_cub

            print(
                f"    Cub replaced worst coyote "
                f"(fitness {f_cub:.6f})"
            )

    # -------------------------------------------------
    # BEST FITNESS THIS YEAR
    # -------------------------------------------------

    best_this_year = np.max(fitness_scores)

    best_fitness_per_year.append(best_this_year)

    best_i = np.argmax(fitness_scores)

    lr_b, gm_b, ed_b, bs_b = decode_candidate(
        coyotes[best_i]
    )

    print(
        f"  Best Fitness : {best_this_year:.6f} | "
        f"LR={lr_b:.5f} | "
        f"Gamma={gm_b:.4f} | "
        f"EpsDecay={ed_b:.4f} | "
        f"Batch={bs_b}"
    )

# =========================================================
# EXTRACT OPTIMAL HYPERPARAMETERS FROM CPO
# =========================================================

best_coyote_idx = np.argmax(fitness_scores)

best_coyote     = coyotes[best_coyote_idx]

OPT_LR, OPT_GAMMA, OPT_EPSILON_DECAY, OPT_BATCH_SIZE = \
    decode_candidate(best_coyote)

print("\n" + "=" * 60)
print("CPO OPTIMAL HYPERPARAMETERS")
print("=" * 60)

print(f"""
Learning Rate   : {OPT_LR:.6f}
Gamma           : {OPT_GAMMA:.6f}
Epsilon Decay   : {OPT_EPSILON_DECAY:.6f}
Batch Size      : {OPT_BATCH_SIZE}
Best Fitness    : {fitness_scores[best_coyote_idx]:.6f}
""")

# =========================================================
# STEP 20 — MAIN D3QN TRAINING WITH OPTIMAL HPs
# =========================================================

print("\n" + "=" * 60)
print("MAIN D3QN TRAINING WITH CPO-OPTIMIZED HYPERPARAMETERS")
print("=" * 60)

# ---------------------------------------------------------
# HYPERPARAMETERS (from CPO)
# ---------------------------------------------------------

LR            = OPT_LR
GAMMA         = OPT_GAMMA
EPSILON       = 1.0
EPSILON_MIN   = 0.01
EPSILON_DECAY = OPT_EPSILON_DECAY
BATCH_SIZE    = OPT_BATCH_SIZE
MEMORY_SIZE   = 10000
EPISODES      = 15
TARGET_UPDATE = 5

# ---------------------------------------------------------
# BUILD FINAL NETWORKS
# ---------------------------------------------------------

policy_net = DuelingDQN(
    STATE_DIM,
    NUM_ACTIONS
).to(device)

target_net = DuelingDQN(
    STATE_DIM,
    NUM_ACTIONS
).to(device)

target_net.load_state_dict(
    policy_net.state_dict()
)

optimizer = optim.Adam(
    policy_net.parameters(),
    lr=LR
)

criterion = nn.MSELoss()

memory = ReplayBuffer(MEMORY_SIZE)

# ---------------------------------------------------------
# STORAGE
# ---------------------------------------------------------

episode_rewards    = []
episode_losses     = []
energy_history     = []
throughput_history = []
spectral_history   = []
fairness_history   = []
latency_history    = []

# ---------------------------------------------------------
# TRAINING LOOP
# ---------------------------------------------------------

print("\nStarting D3QN Training...")

for episode in range(EPISODES):

    total_reward = 0
    total_loss   = 0

    # =====================================================
    # DYNAMIC ENVIRONMENT
    # =====================================================

    fading = np.random.rayleigh(
        scale=1.0,
        size=RL_USERS
    )

    traffic_load = np.random.uniform(
        0.5, 1.5, RL_USERS
    )

    interference_dynamic = np.random.uniform(
        0.01, 0.2, RL_USERS
    )

    sinr_dynamic = sinr_input * fading

    throughput_dynamic = (
        throughput_input * fading * traffic_load
    )

    se_dynamic = se_input * fading

    # =====================================================
    # USER LOOP
    # =====================================================

    for idx in range(RL_USERS - 1):

        state      = state_space[idx]
        next_state = state_space[idx + 1]

        # -------------------------------------------------
        # ACTION
        # -------------------------------------------------

        if random.random() < EPSILON:

            action = random.randint(0, NUM_ACTIONS - 1)

        else:

            with torch.no_grad():

                state_tensor = torch.FloatTensor(
                    state
                ).unsqueeze(0).to(device)

                qvals = policy_net(state_tensor)

                action = torch.argmax(qvals).item()

        # -------------------------------------------------
        # ENVIRONMENT
        # -------------------------------------------------

        throughput   = throughput_dynamic[idx]
        se           = se_dynamic[idx]
        interference = interference_dynamic[idx]
        power        = (action + 1) * 0.2

        fairness = (
            np.sum(throughput_dynamic) ** 2
        ) / (
            RL_USERS * np.sum(throughput_dynamic ** 2)
        )

        reward = compute_reward(
            throughput,
            se,
            power,
            interference,
            fairness
        )

        done = False

        memory.push(
            state,
            action,
            reward,
            next_state,
            done
        )

        total_reward += reward

        # -------------------------------------------------
        # TRAIN
        # -------------------------------------------------

        if len(memory) > BATCH_SIZE:

            states, actions, rewards, \
                next_states, dones = memory.sample(BATCH_SIZE)

            states      = torch.FloatTensor(states).to(device)
            actions     = torch.LongTensor(actions).to(device)
            rewards     = torch.FloatTensor(rewards).to(device)
            next_states = torch.FloatTensor(next_states).to(device)
            dones       = torch.FloatTensor(dones).to(device)

            current_q = policy_net(states).gather(
                1, actions.unsqueeze(1)
            ).squeeze(1)

            next_actions = policy_net(next_states).argmax(1)

            next_q = target_net(next_states).gather(
                1, next_actions.unsqueeze(1)
            ).squeeze(1)

            target_q = rewards + (
                GAMMA * next_q * (1 - dones)
            )

            loss = criterion(
                current_q,
                target_q.detach()
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

    # =====================================================
    # TARGET UPDATE
    # =====================================================

    if episode % TARGET_UPDATE == 0:

        target_net.load_state_dict(
            policy_net.state_dict()
        )

    # =====================================================
    # EPSILON DECAY
    # =====================================================

    EPSILON = max(
        EPSILON_MIN,
        EPSILON * EPSILON_DECAY
    )

    # =====================================================
    # METRICS
    # =====================================================

    avg_reward = total_reward / RL_USERS
    avg_loss   = total_loss   / RL_USERS

    episode_rewards.append(avg_reward)
    episode_losses.append(avg_loss)

    episode_ee      = np.mean(throughput_dynamic / (power + 1e-12))
    episode_se      = np.mean(se_dynamic)
    episode_tp      = np.mean(throughput_dynamic)
    episode_fairness = fairness
    episode_latency = np.mean(1 / (sinr_dynamic + 30))

    energy_history.append(episode_ee)
    throughput_history.append(episode_tp)
    spectral_history.append(episode_se)
    fairness_history.append(episode_fairness)
    latency_history.append(episode_latency)

    print(f"""
Episode    : {episode+1}/{EPISODES}
Reward     : {avg_reward:.4f}
Loss       : {avg_loss:.6f}
Throughput : {episode_tp:.2f} Mbps
SE         : {episode_se:.4f}
Fairness   : {episode_fairness:.4f}
Latency    : {episode_latency:.6f}
Epsilon    : {EPSILON:.4f}
""")

# =========================================================
# FINAL RESULTS
# =========================================================

print("\n" + "=" * 60)
print("FINAL D3QN RESULTS")
print("=" * 60)

print(f"""
Final Average Reward      : {np.mean(episode_rewards):.4f}
Final Average Loss        : {np.mean(episode_losses):.6f}
Final Throughput (Mbps)   : {np.mean(throughput_history):.2f}
Final Spectral Efficiency : {np.mean(spectral_history):.4f}
Final Energy Efficiency   : {np.mean(energy_history):.2f}
Final Fairness Index      : {np.mean(fairness_history):.4f}
Final Latency             : {np.mean(latency_history):.6f}
""")

# =========================================================
# STEP 21 — PLOTS
# =========================================================

episodes_axis = np.arange(1, EPISODES + 1)

# =========================================================
# REWARD
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, episode_rewards, linewidth=3,color="#7F2020")

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Reward",fontweight="bold")
plt.title("Reward vs Episodes",fontweight="bold")
plt.savefig('Reward vs Episodes.png',dpi=800)
plt.tight_layout()

# =========================================================
# LOSS
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, episode_losses, linewidth=3,color="#744577")

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Loss",fontweight="bold")
plt.title("Loss vs Episodes",fontweight="bold")
plt.savefig('Loss.png',dpi=800)
plt.tight_layout()

# =========================================================
# THROUGHPUT
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, throughput_history, linewidth=3,color="#CA5995")

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Throughput (Mbps)",fontweight="bold")
plt.title("Throughput vs Episodes",fontweight="bold")
plt.savefig('Throughput.png',dpi=800)
plt.tight_layout()

# =========================================================
# ENERGY EFFICIENCY
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, energy_history, linewidth=3,color='#6E1A37')

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Energy Efficiency",fontweight="bold")
plt.title("Energy Efficiency vs Episodes",fontweight="bold")
plt.savefig('Energy Efficiency.png',dpi=800)
plt.tight_layout()

# =========================================================
# SPECTRAL EFFICIENCY
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, spectral_history, linewidth=3,color='#313E17')

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Spectral Efficiency",fontweight="bold")
plt.title("Spectral Efficiency vs Episodes",fontweight="bold")
plt.savefig('Spectral Efficiency.png',dpi=800)
plt.tight_layout()

# =========================================================
# FAIRNESS
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, fairness_history, linewidth=3,color='#C44A3A')

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Fairness",fontweight="bold")
plt.title("Fairness vs Episodes",fontweight="bold")
plt.savefig('Fairness.png',dpi=800)
plt.tight_layout()

# =========================================================
# LATENCY
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, latency_history, linewidth=3,color='#612D53')

plt.xlabel("Episodes",fontweight="bold")
plt.ylabel("Latency",fontweight="bold")
plt.title("Latency vs Episodes",fontweight="bold")
plt.savefig('Latency.png',dpi=800)
plt.tight_layout()

# =========================================================
# CPO CONVERGENCE PLOT
# =========================================================

plt.figure(figsize=(8, 6))

plt.plot(
    np.arange(1, CPO_YEARS + 1),
    best_fitness_per_year,
    linewidth=3,
    marker='o',
    markersize=8,color='#537D96'
)

plt.xlabel(
    "CPO Year",
    fontsize=18,
    fontweight='bold'
)

plt.ylabel(
    "Best Fitness (Avg Reward)",
    fontsize=18,
    fontweight='bold'
)

plt.title(
    "CPO Hyperparameter Optimization Convergence",
    fontsize=18,
    fontweight='bold'
)



plt.xticks(fontsize=18, fontweight='bold')
plt.yticks(fontsize=18, fontweight='bold')

plt.tight_layout()
plt.savefig(
    'CPO_Hyperparameter_Optimization_Convergence.png',
    dpi=800)
# =========================================================
# D3QN CONVERGENCE PLOT (SMOOTHED)
# =========================================================

def moving_average(data, window_size=3):

    return np.convolve(
        data,
        np.ones(window_size) / window_size,
        mode='same'
    )

reward_smooth = moving_average(episode_rewards, window_size=3)

plt.figure(figsize=(8, 6))

plt.plot(episodes_axis, reward_smooth, linewidth=3,color='#576A8F')

plt.xlabel(
    "Episodes",
    fontsize=18,
    fontweight='bold'
)

plt.ylabel(
    "Average Reward",
    fontsize=18,
    fontweight='bold'
)

plt.title(
    "D3QN Convergence Plot (CPO-Optimized)",
    fontsize=18,
    fontweight='bold'
)



plt.xticks(fontsize=18, fontweight='bold')
plt.yticks(fontsize=18, fontweight='bold')

plt.tight_layout()
plt.savefig('DQN_Convergence.png',dpi=800)
# =========================================================
# SHOW ALL PLOTS
# =========================================================

plt.show()

# =========================================================
# SAVE RESULTS
# =========================================================

np.save("Rewards.npy",           episode_rewards)
np.save("Loss.npy",              episode_losses)
np.save("Throughput.npy",        throughput_history)
np.save("EnergyEfficiency.npy",  energy_history)
np.save("SpectralEfficiency.npy", spectral_history)
np.save("Fairness.npy",          fairness_history)
np.save("Latency.npy",           latency_history)
np.save("CPO_Fitness.npy",       best_fitness_per_year)

np.save(
    "CPO_OptimalHyperparams.npy",
    np.array([
        OPT_LR,
        OPT_GAMMA,
        OPT_EPSILON_DECAY,
        float(OPT_BATCH_SIZE)
    ])
)

print("\nALL RESULTS SAVED SUCCESSFULLY!")
print("\nDONE SUCCESSFULLY!")