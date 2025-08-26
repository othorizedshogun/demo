import os
import chess
import chess.svg
import torch
from agent import Agent
import chess.pgn
import random
from huggingface_hub import hf_hub_download
import streamlit as st
import time

# Fix for permission denied issue in Hugging Face Spaces
HF_HOME = "/tmp/huggingface"
os.environ["HF_HOME"] = HF_HOME
os.makedirs(HF_HOME, exist_ok=True)

st.set_page_config(page_title="Self-Play Demo", layout="centered")


# Famous positions split by phase
FAMOUS_POSITIONS = {
    "Opening": {
        "Ruy Lopez, Morphy Defense": "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 4",
        "Sicilian Defense (Najdorf)": "rnbqkb1r/pp2pppp/5n2/2pp4/3P4/2N1PN2/PPP2PPP/R1BQKB1R w KQkq - 2 5",
        "French Defense (Classical)": "rnbqkb1r/ppp2ppp/4pn2/3p4/3P4/2N1PN2/PPP2PPP/R1BQKB1R w KQkq - 4 4",
    },
    "Middlegame": {
        "Kasparov vs. Karpov, 1985": "r1bq1rk1/ppp2ppp/2n2n2/2bp4/4P3/2N1BN2/PPP2PPP/R2Q1RK1 w - - 2 9",
        "Fischer vs. Spassky, 1972": "r1bq1rk1/ppp2ppp/2n2n2/2bp4/4P3/2N1BN2/PPP2PPP/R2Q1RK1 w - - 2 9",
    },
    "Endgame": {
        "Lasker vs. Bauer, 1889": "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1",
        "Philidor Position": "8/8/8/8/8/2k5/2P5/2K5 w - - 0 1",
        "Lucena Position": "8/8/8/8/2k5/1P6/1K6/8 w - - 0 1",
    },
}

# Session state for self-play
if "sp_fen" not in st.session_state:
    st.session_state.sp_fen = list(FAMOUS_POSITIONS.values())[0]
if "sp_board" not in st.session_state:
    st.session_state.sp_board = chess.Board(st.session_state.sp_fen)
if "sp_moves" not in st.session_state:
    st.session_state.sp_moves = []
if "sp_playing" not in st.session_state:
    st.session_state.sp_playing = False
if "sp_result" not in st.session_state:
    st.session_state.sp_result = None
if "sp_winner" not in st.session_state:
    st.session_state.sp_winner = None
if "sp_agent" not in st.session_state:
    st.session_state.sp_agent = None


# Model loading
@st.cache_resource
def load_agent():
    MODEL_REPO = "FlameF0X/o2"
    MODEL_FILENAME = "o2_agent_latest.pth"
    MODEL_CACHE_DIR = HF_HOME
    try:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO, filename=MODEL_FILENAME, cache_dir=MODEL_CACHE_DIR
        )
        agent = Agent()
        agent.model.load_state_dict(
            torch.load(model_path, map_location=torch.device("cpu"))
        )
        agent.model.eval()
        return agent
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


if st.session_state.sp_agent is None:
    with st.spinner("Loading o2 model..."):
        st.session_state.sp_agent = load_agent()

st.title("🤖 Self-Play Chess Demo")

# Position selection (split by phase)
st.sidebar.header("Choose a Famous Position")
phase = st.sidebar.selectbox(
    "Game phase:", list(FAMOUS_POSITIONS.keys()), key="sp_phase"
)
scenario_names = list(FAMOUS_POSITIONS[phase].keys())
default_idx = 0
for i, fen in enumerate(FAMOUS_POSITIONS[phase].values()):
    if fen == st.session_state.sp_fen:
        default_idx = i
        break
scenario = st.sidebar.selectbox(
    "Scenario:", scenario_names, index=default_idx, key="sp_scenario"
)
if st.sidebar.button("Load Position"):
    st.session_state.sp_fen = FAMOUS_POSITIONS[phase][scenario]
    st.session_state.sp_board = chess.Board(st.session_state.sp_fen)
    st.session_state.sp_moves = []
    st.session_state.sp_result = None
    st.session_state.sp_winner = None
    st.session_state.sp_playing = False
    st.rerun()

# Board display
board = st.session_state.sp_board
moves = st.session_state.sp_moves
playing = st.session_state.sp_playing
result = st.session_state.sp_result
winner = st.session_state.sp_winner
agent = st.session_state.sp_agent

col1, col2 = st.columns([2, 1])

with col1:
    svg_board = chess.svg.board(
        board=board, lastmove=board.peek() if board.move_stack else None, size=400
    )
    st.markdown(
        f'<div style="display: flex; justify-content: center;">{svg_board}</div>',
        unsafe_allow_html=True,
    )
    st.write(f"**Turn:** {'White' if board.turn else 'Black'}")
    if winner:
        st.success(f"Winner: {winner}")
    elif result == "1/2-1/2":
        st.info("Draw!")

with col2:
    st.write("### Controls")
    if not playing and not board.is_game_over():
        if st.button("Start Self-Play", key="sp_start"):
            st.session_state.sp_playing = True
            st.rerun()
    if playing and not board.is_game_over():
        if st.button("Pause", key="sp_pause"):
            st.session_state.sp_playing = False
            st.rerun()
    if not playing and not board.is_game_over():
        if st.button("Step", key="sp_step"):
            st.session_state.sp_playing = True
            st.rerun()
    if st.button("Reset", key="sp_reset"):
        st.session_state.sp_board = chess.Board(st.session_state.sp_fen)
        st.session_state.sp_moves = []
        st.session_state.sp_result = None
        st.session_state.sp_winner = None
        st.session_state.sp_playing = False
        st.rerun()
    st.write("### PGN")
    if moves:
        game = chess.pgn.Game()
        node = game
        temp_board = chess.Board(st.session_state.sp_fen)
        for uci in moves:
            move = chess.Move.from_uci(uci)
            if move in temp_board.legal_moves:
                node = node.add_main_variation(move)
                temp_board.push(move)
            else:
                # Skip illegal moves to avoid errors
                continue
        st.code(str(game), language="pgn")

# Self-play logic (step or auto)
if playing and not board.is_game_over():
    move = None
    if agent:
        move = agent.select_move(
            board,
            use_mcts=True,
            simulations=30,
            temperature=0.8 if len(moves) < 10 else 0.0,
        )
    else:
        move = random.choice(list(board.legal_moves))
    if move:
        board.push(move)
        moves.append(move.uci())
        st.session_state.sp_moves = moves
        if board.is_game_over():
            st.session_state.sp_result = board.result()
            if board.result() == "1-0":
                st.session_state.sp_winner = "White"
            elif board.result() == "0-1":
                st.session_state.sp_winner = "Black"
            else:
                st.session_state.sp_winner = None
            st.session_state.sp_playing = False
        else:
            time.sleep(0.7)
            st.rerun()

# Show result if game over
if board.is_game_over() and not winner:
    st.session_state.sp_result = board.result()
    if board.result() == "1-0":
        st.session_state.sp_winner = "White"
    elif board.result() == "0-1":
        st.session_state.sp_winner = "Black"
    else:
        st.session_state.sp_winner = None
    st.session_state.sp_playing = False
    st.rerun()
