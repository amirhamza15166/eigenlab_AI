"""EigenLab AI - Streamlit edition.
Eigenvalues, eigenvectors and PCA, solved live step by step.
Group 5: Syed Faiz Ul Hussanain, Amir Hamza, Rahid, Imad Ali Shah, Abdul Sami.
"""
import numpy as np
import streamlit as st

st.set_page_config(page_title="EigenLab AI", page_icon="🧮", layout="wide")
st.title("EigenLab AI")
st.caption("Eigenvalues, eigenvectors and PCA, solved live step by step. "
           "Group 5 linear algebra project. Live React/FastAPI version: https://eigenlab-ai.vercel.app")

tab1, tab2, tab3 = st.tabs(["Matrix solver", "PCA laboratory", "AI application"])

with tab1:
    st.subheader("Find eigenvalues and eigenvectors for a square matrix")
    n = st.selectbox("Matrix order", [2, 3], index=0)
    defaults = {2: [[4.0, 2.0], [1.0, 3.0]],
                3: [[2.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 3.0]]}
    cols = st.columns(n)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            A[i, j] = cols[j].number_input(f"A[{i+1},{j+1}]", value=defaults[n][i][j],
                                           step=1.0, key=f"a{n}_{i}_{j}")
    if st.button("Solve matrix", type="primary"):
        values, vectors = np.linalg.eig(A)
        order = np.argsort(values.real)[::-1]
        values, vectors = values[order], vectors[:, order]
        st.write("**Matrix A**")
        st.dataframe(A)
        for k, (lam, v) in enumerate(zip(values, vectors.T), 1):
            lam_txt = f"{lam.real:.4f}" if abs(lam.imag) < 1e-10 else f"{lam.real:.4f} {lam.imag:+.4f}i"
            st.write(f"**λ{k} = {lam_txt}**, eigenvector v{k} = "
                     + ", ".join(f"{x.real:.4f}" if abs(x.imag) < 1e-10 else f"{x.real:.4f}{x.imag:+.4f}i" for x in v))
            residual = A @ v - lam * v
            st.write(f"Verification Av − λv = {np.round(residual, 10)}")
        st.write(f"Trace check: sum of eigenvalues = {values.sum().real:.4f}, trace(A) = {np.trace(A):.4f}")
        st.write(f"Determinant check: product of eigenvalues = {values.prod().real:.4f}, det(A) = {np.linalg.det(A):.4f}")
        if n == 2:
            st.info("Working: det(A − λI) = 0 gives the characteristic equation; "
                    "for the default matrix λ² − 7λ + 10 = (λ − 5)(λ − 2), so λ = 5 and 2, "
                    "with eigenvectors (2, 1) and (−1, 1).")

def run_pca(X, label):
    mu = X.mean(axis=0)
    Xc = X - mu
    C = Xc.T @ Xc / (len(X) - 1)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    lam, V = lam[order], V[:, order]
    evr = 100 * lam / lam.sum()
    st.write(f"**{label}**")
    st.write("Means:", np.round(mu, 4))
    st.write("Covariance matrix:")
    st.dataframe(np.round(C, 4))
    st.write("Eigenvalues:", np.round(lam, 4))
    st.write("Principal component directions (columns):")
    st.dataframe(np.round(V, 4))
    st.write("Explained variance %:", np.round(evr, 2))
    k = st.slider("Components to keep", 1, X.shape[1], 1, key=f"k_{label}")
    scores = Xc @ V[:, :k]
    X_hat = scores @ V[:, :k].T + mu
    mse = float(np.mean((X - X_hat) ** 2))
    st.write(f"Variance retained with {k} component(s): {evr[:k].sum():.2f}%")
    st.write(f"Reconstruction MSE: {mse:.4f}")
    st.write("Scores:")
    st.dataframe(np.round(scores, 4))
    st.write("Reconstructed data:")
    st.dataframe(np.round(X_hat, 4))
    return lam, V, evr, mse

with tab2:
    st.subheader("PCA laboratory")
    st.write("Edit the data (one row per observation, comma separated), then run PCA.")
    text = st.text_area("Data", "1,2\n2,1\n4,5\n5,4\n6,7\n7,6\n8,9\n9,8", height=180)
    if st.button("Run PCA", type="primary"):
        try:
            X = np.array([[float(v) for v in row.split(",")] for row in text.strip().splitlines() if row.strip()])
            run_pca(X, "PCA result")
        except Exception as exc:
            st.error(f"Could not read data: {exc}")

with tab3:
    st.subheader("AI application: vibration-sensor compression")
    st.write("Two correlated vibration sensors on a machine repeat the same information. "
             "PCA replaces both readings with one principal component score. "
             "Illustrative teaching data: 8 windows, 2 sensors (mm/s).")
    X = np.array([[1,2],[2,1],[4,5],[5,4],[6,7],[7,6],[8,9],[9,8]], dtype=float)
    st.dataframe(X)
    lam, V, evr, mse = run_pca(X, "Vibration case study")
    st.success(f"One component keeps {evr[0]:.2f}% of variance at MSE {mse:.2f} (mm/s)², "
               f"storing 12 values instead of 16 including the model. "
               "Retained variance is not accuracy, and discarded parts can still matter.")
