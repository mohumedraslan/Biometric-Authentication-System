
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from error_analysis import clear_logs, detect_auth_error, load_logs, log_event, run_noise_experiment
from face_auth import (
    default_threshold,
    delete_user,
    draw_face_box,
    enroll_face,
    get_backend_name,
    get_user_image_path,
    identify_face,
    list_users,
    load_image_bgr,
    verify_face,
)
from noise_utils import NOISE_TYPES, apply_noise, calculate_psnr


st.set_page_config(page_title="Forensic Face Authentication", page_icon="🔐", layout="wide")
st.title("🔐 Forensic Face Authentication & Noise Analysis")
st.caption(f"Forensic Analysis Project — Dr. Mohamed Yas | Active Engine: **{get_backend_name()}**")

# Sidebar settings
with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Authentication Threshold", 0.20, 0.95, float(default_threshold()), 0.02)
    st.metric("Enrolled Users", len(list_users()))
    st.caption("Images are stored simply in `database/{username}.jpg`.")


def get_input_image(key_prefix: str):
    """Let the user either upload a face photo or capture one with the webcam."""
    source = st.radio("Input Source", ["Upload Image", "Webcam"], horizontal=True, key=f"{key_prefix}_src")
    if source == "Upload Image":
        file = st.file_uploader("Choose a face image", type=["jpg", "jpeg", "png", "bmp"], key=f"{key_prefix}_up")
        return load_image_bgr(file) if file is not None else None
    cam = st.camera_input("Take a photo", key=f"{key_prefix}_cam")
    return load_image_bgr(cam) if cam is not None else None


tab1, tab2, tab3, tab4 = st.tabs([
    "1. Enroll Face",
    "2. Verify & Identify",
    "3. Noise Impact & Error Rate",
    "4. Authentication Error Log",
])


# ---------------------------------------------------------------------
# TAB 1: ENROLLMENT
# ---------------------------------------------------------------------
with tab1:
    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.subheader("Enroll a New Person")
        username = st.text_input("Person Name / ID", placeholder="e.g. Mohamed")
        img_bgr = get_input_image("enroll")
        if img_bgr is not None:
            st.image(cv2.cvtColor(draw_face_box(img_bgr), cv2.COLOR_BGR2RGB), caption="Face Preview", width=320)
            if st.button("Save to Database", type="primary"):
                ok, msg = enroll_face(username, img_bgr)
                (st.success if ok else st.error)(msg)
                if ok:
                    st.rerun()

    with c2:
        st.subheader("Enrolled People (`database/`)")
        users = list_users()
        if not users:
            st.info("No users enrolled yet.")
        else:
            st.dataframe(pd.DataFrame({"Enrolled User": users}), use_container_width=True, hide_index=True)
            del_name = st.selectbox("Remove a user", users)
            if st.button("Delete User"):
                delete_user(del_name)
                st.warning(f"Deleted '{del_name}'.")
                st.rerun()


# ---------------------------------------------------------------------
# TAB 2: VERIFICATION (1:1) & IDENTIFICATION (1:N) + ERROR DETECTION
# ---------------------------------------------------------------------
with tab2:
    users = list_users()
    if not users:
        st.warning("Please enroll at least one face in Tab 1 first.")
    else:
        mode = st.radio("Mode", ["1:1 Verification (Check Claimed Identity)", "1:N Identification (Recognize Person)"], horizontal=True)

        col_n1, col_n2, col_n3 = st.columns(3)
        noise_type = col_n1.selectbox("Apply Noise (Optional)", list(NOISE_TYPES.keys()), format_func=lambda k: NOISE_TYPES[k])
        noise_level = col_n2.slider("Noise Level", 0.0, 1.0, 0.0 if noise_type == "none" else 0.4, 0.1)
        true_user = col_n3.selectbox("True Identity (to detect Auth Errors)", ["(Not Specified)", "IMPOSTOR"] + users)

        claimed = st.selectbox("Claimed Username", users) if mode.startswith("1:1") else None
        probe_bgr = get_input_image("auth")

        if probe_bgr is not None and st.button("Run Authentication", type="primary"):
            noisy_bgr = apply_noise(probe_bgr, noise_type, noise_level)
            psnr = calculate_psnr(probe_bgr, noisy_bgr)

            if mode.startswith("1:1"):
                res = verify_face(claimed, noisy_bgr, threshold=threshold)
                err_type = detect_auth_error("verification", res["authenticated"], res["face_detected"], claimed, res["predicted_user"], true_user)
                score = res["score"]
                pred_user = res["predicted_user"]
            else:
                res = identify_face(noisy_bgr, threshold=threshold)
                err_type = detect_auth_error("identification", res["authenticated"], res["face_detected"], None, res["predicted_user"], true_user)
                score = res["top_score"]
                pred_user = res["predicted_user"]

            # Save attempt to log
            log_event({
                "mode": "1:1 Verify" if mode.startswith("1:1") else "1:N Identify",
                "claimed": claimed or "-",
                "predicted": pred_user,
                "true_user": true_user,
                "score": score,
                "threshold": threshold,
                "authenticated": res["authenticated"],
                "noise": NOISE_TYPES[noise_type],
                "noise_level": noise_level,
                "error_type": err_type,
            })

            # Display results
            if res["authenticated"]:
                st.success(f"✅ {res['message']}")
            else:
                st.error(f"❌ {res['message']}")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Similarity Score", f"{score:.3f}")
            m2.metric("Threshold", f"{threshold:.2f}")
            m3.metric("Image PSNR", f"{psnr:.1f} dB")
            m4.metric("Error Detection", err_type)

            if err_type in ("FALSE_ACCEPT", "FALSE_REJECT", "MISIDENTIFICATION", "NO_FACE_ERROR"):
                st.warning(f"⚠️ Authentication Error Detected: **{err_type}**")

            im1, im2 = st.columns(2)
            im1.image(cv2.cvtColor(probe_bgr, cv2.COLOR_BGR2RGB), caption="Original Probe", width=300)
            im2.image(cv2.cvtColor(draw_face_box(noisy_bgr), cv2.COLOR_BGR2RGB), caption=f"Tested Image ({NOISE_TYPES[noise_type]}, level={noise_level})", width=300)

            if mode.startswith("1:N") and res["all_scores"]:
                st.subheader("All Database Scores")
                st.dataframe(pd.DataFrame([{"User": s["user"], "Similarity": s["similarity"]} for s in res["all_scores"]]), use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------
# TAB 3: NOISE IMPACT & ERROR RATE MEASUREMENT
# ---------------------------------------------------------------------
with tab3:
    st.subheader("Measure How Noise Affects Accuracy & Error Rate")
    users = list_users()
    if not users:
        st.warning("Enroll at least one face in Tab 1 first (2+ faces recommended for real impostor FAR testing).")
    else:
        if len(users) == 1:
            st.info("Tip: Enroll 2 or more different faces in Tab 1 to test cross-user impostors (currently using 1 enrolled user + a synthetic impostor control).")

        # Visual Noise Preview on an enrolled face
        preview_user = st.selectbox("Preview Noise on Enrolled Face", users)
        sample_img = load_image_bgr(get_user_image_path(preview_user))
        prev_lvl = st.slider("Preview Noise Level", 0.1, 1.0, 0.5, 0.1)

        cols = st.columns(6)
        for col, (nkey, nlabel) in zip(cols, NOISE_TYPES.items()):
            deg = apply_noise(sample_img, nkey, 0.0 if nkey == "none" else prev_lvl)
            col.image(cv2.cvtColor(deg, cv2.COLOR_BGR2RGB), caption=nlabel, use_container_width=True)

        st.divider()
        selected_noises = st.multiselect(
            "Select Noise Types for Experiment",
            [k for k in NOISE_TYPES if k != "none"],
            default=["gaussian", "salt_pepper", "gaussian_blur", "motion_blur", "darkness"],
            format_func=lambda k: NOISE_TYPES[k],
        )

        if st.button("Run Noise & Error Rate Experiment", type="primary"):
            if not selected_noises:
                st.warning("Select at least one noise type.")
            else:
                with st.spinner("Testing face authentication across noise levels..."):
                    df = run_noise_experiment(selected_noises, levels=[0.0, 0.2, 0.4, 0.6, 0.8], threshold=threshold)
                st.session_state["noise_df"] = df

        if "noise_df" in st.session_state:
            df = st.session_state["noise_df"]
            st.dataframe(df, use_container_width=True, hide_index=True)

            # Simple 2-panel Matplotlib plot: Error Rate (%) & Accuracy (%) vs Noise Level
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
            for nlabel, group in df.groupby("Noise Type"):
                ax1.plot(group["Noise Level"], group["Error Rate (%)"], marker="o", linewidth=2, label=nlabel)
                ax2.plot(group["Noise Level"], group["Avg Genuine Score"], marker="s", linewidth=2, label=nlabel)

            ax1.set_title("Authentication Error Rate (%) vs. Noise Level")
            ax1.set_xlabel("Noise Level")
            ax1.set_ylabel("Error Rate (%)")
            ax1.set_ylim(-2, 105)
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)

            ax2.axhline(threshold, color="red", linestyle="--", label=f"Threshold ({threshold:.2f})")
            ax2.set_title("Genuine Similarity Score vs. Noise Level")
            ax2.set_xlabel("Noise Level")
            ax2.set_ylabel("Similarity Score")
            ax2.set_ylim(0, 1.05)
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8)

            fig.tight_layout()
            st.pyplot(fig)

            st.download_button(
                "Download Results CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="noise_error_rate_results.csv",
                mime="text/csv",
            )


# ---------------------------------------------------------------------
# TAB 4: AUTHENTICATION ERROR LOG
# ---------------------------------------------------------------------
with tab4:
    st.subheader("Detected Authentication Errors")
    logs = load_logs()
    if not logs:
        st.info("No authentication attempts logged yet. Test Verification or Identification in Tab 2.")
    else:
        df_log = pd.DataFrame(logs)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Tests", len(df_log))
        c2.metric("False Accepts (FAR)", int((df_log["error_type"] == "FALSE_ACCEPT").sum()))
        c3.metric("False Rejects (FRR)", int((df_log["error_type"] == "FALSE_REJECT").sum()))
        c4.metric("No-Face / MisID Errors", int(df_log["error_type"].isin(["NO_FACE_ERROR", "MISIDENTIFICATION"]).sum()))

        st.dataframe(df_log, use_container_width=True, hide_index=True)
        if st.button("Clear Log"):
            clear_logs()
            st.rerun()
