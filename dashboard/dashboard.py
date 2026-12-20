from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# =====================================================================
# KONFIGURASI HALAMAN & KONSTANTA
# =====================================================================
st.set_page_config(
    page_title="Zomato Delivery Operations Dashboard",
    page_icon=":material/local_shipping:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#CB202D"
SECONDARY = "#2D3748"
TEAL = "#0D9488"
AMBER = "#D97706"
BLUE = "#2563EB"
MUTED = "#64748B"

TRAFFIC_ORDER = ["Low", "Medium", "High", "Jam", "Unknown"]
DAY_ORDER = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
SLOT_ORDER = ["Pagi (08-10)", "Siang (11-14)", "Sore (15-17)", "Malam/Peak (18-21)", "Larut (22-00)"]
DIST_ORDER = ["0–5 km", "5–10 km", "10–15 km", ">15 km"]

BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "main_data.csv"
MODEL_RESULTS_PATH = BASE_DIR / "model_results.csv"

NUM_COLS = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "distance_km",
    "prep_time_min",
    "Vehicle_condition",
    "multiple_deliveries",
    "order_hour",
]
CAT_COLS = [
    "Weather_conditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]


# =====================================================================
# PEMUATAN DATA & MODEL (CACHED)
# =====================================================================
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Order_Date"] = pd.to_datetime(df["Order_Date"])
    return df


@st.cache_data
def load_model_results(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(path)
    metrics = raw[raw["row_type"] == "metric"][["Model", "MAE (menit)", "RMSE (menit)", "R2"]].reset_index(drop=True)
    fi = raw[raw["row_type"] == "feature_importance"][["Feature", "Importance"]].sort_values("Importance", ascending=False).reset_index(drop=True)
    return metrics, fi


@st.cache_resource(show_spinner="Menyiapkan model simulator estimasi waktu antar...")
def train_simulator_model(data_path: Path) -> Pipeline:
    df_model = pd.read_csv(data_path)
    X = df_model[NUM_COLS + CAT_COLS]
    y = df_model["Time_taken (min)"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    pipe = Pipeline([
        ("pre", pre),
        ("reg", RandomForestRegressor(n_estimators=100, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1)),
    ])
    pipe.fit(X, y)
    return pipe


if not MAIN_DATA_PATH.exists():
    st.error(
        f"File data tidak ditemukan di `{MAIN_DATA_PATH}`. Jalankan notebook `ML_ZakiYamaniQuthub.ipynb` terlebih dahulu untuk menghasilkan data dashboard.",
        icon=":material/error:",
    )
    st.stop()

df = load_data(MAIN_DATA_PATH)
metrics_df, fi_df = load_model_results(MODEL_RESULTS_PATH) if MODEL_RESULTS_PATH.exists() else (pd.DataFrame(), pd.DataFrame())

# =====================================================================
# SIDEBAR FILTER
# =====================================================================
with st.sidebar:
    st.title(":material/local_shipping: Zomato Ops")
    st.caption("Filter interaktif untuk mengeksplorasi performa operasional pengiriman.")
    st.divider()

    min_date = df["Order_Date"].min().date()
    max_date = df["Order_Date"].max().date()
    date_range = st.date_input(
        "Rentang tanggal pesanan",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="filter_date",
    )

    city_options = sorted(df["City"].unique().tolist())
    selected_cities = st.multiselect(
        "Tipe wilayah kota",
        options=city_options,
        default=city_options,
        key="filter_city",
    )

    weather_options = sorted(df["Weather_conditions"].unique().tolist())
    selected_weather = st.multiselect(
        "Kondisi cuaca",
        options=weather_options,
        default=weather_options,
        key="filter_weather",
    )

    traffic_options = [t for t in TRAFFIC_ORDER if t in df["Road_traffic_density"].unique()]
    selected_traffic = st.multiselect(
        "Kepadatan lalu lintas",
        options=traffic_options,
        default=traffic_options,
        key="filter_traffic",
    )

    vehicle_options = sorted(df["Type_of_vehicle"].unique().tolist())
    selected_vehicles = st.multiselect(
        "Tipe kendaraan",
        options=vehicle_options,
        default=vehicle_options,
        key="filter_vehicle",
    )

    st.divider()
    st.caption("Dataset: Zomato Delivery Operations Analytics (Kaggle) · Analisis oleh Zaki Yamani Quthub")

# Terapkan filter
if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
    start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
else:
    start_d = end_d = pd.Timestamp(date_range[0] if isinstance(date_range, (list, tuple)) else date_range)

mask = (
    df["Order_Date"].between(start_d, end_d)
    & df["City"].isin(selected_cities)
    & df["Weather_conditions"].isin(selected_weather)
    & df["Road_traffic_density"].isin(selected_traffic)
    & df["Type_of_vehicle"].isin(selected_vehicles)
)
filtered = df.loc[mask].copy()

# =====================================================================
# HEADER & KPI
# =====================================================================
st.title("Zomato Delivery Operations Analytics")
st.caption(
    f"Eksplorasi faktor operasional dan eksternal yang memengaruhi durasi pengiriman makanan · "
    f"Menampilkan **{len(filtered):,}** dari **{len(df):,}** transaksi ({start_d.strftime('%d %b %Y')} – {end_d.strftime('%d %b %Y')})"
)

if filtered.empty:
    st.warning(
        "Tidak ada data yang sesuai dengan kombinasi filter saat ini. Silakan perluas pilihan filter di sidebar.",
        icon=":material/filter_alt_off:",
        title="Hasil filter kosong",
    )
    st.stop()

avg_time_all = df["Time_taken (min)"].mean()
avg_time = filtered["Time_taken (min)"].mean()
avg_dist = filtered["distance_km"].mean()
avg_rating = filtered["Delivery_person_Ratings"].mean()
pct_slow = filtered["is_slow_gt30"].mean() * 100
delta_time = avg_time - avg_time_all

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.metric("Pesanan", f"{len(filtered):,}", border=True)
with k2:
    st.metric(
        "Waktu rata-rata",
        f"{avg_time:.1f} mnt",
        delta=f"{delta_time:+.1f} mnt",
        delta_color="inverse",
        border=True,
    )
with k3:
    st.metric("Jarak rata-rata", f"{avg_dist:.2f} km", border=True)
with k4:
    st.metric("Rating kurir", f"{avg_rating:.2f}/5", border=True)
with k5:
    st.metric("> 30 menit", f"{pct_slow:.1f}%", border=True)

# =====================================================================
# TAB NAVIGASI
# =====================================================================
tab_sum, tab_ext, tab_time, tab_fleet, tab_map, tab_ml, tab_ins = st.tabs([
    ":material/analytics: Ringkasan",
    ":material/cloud: Eksternal",
    ":material/schedule: Waktu",
    ":material/two_wheeler: Armada",
    ":material/map: Peta",
    ":material/model_training: Model",
    ":material/lightbulb: Insight",
])

# ---------------------------------------------------------------------
# TAB 1: RINGKASAN
# ---------------------------------------------------------------------
with tab_sum:
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig_hist = px.histogram(
            filtered,
            x="Time_taken (min)",
            nbins=30,
            color_discrete_sequence=[PRIMARY],
            title="Distribusi waktu pengiriman (menit)",
        )
        fig_hist.add_vline(
            x=avg_time,
            line_dash="dash",
            line_color=SECONDARY,
            annotation_text=f"Rata-rata: {avg_time:.1f} mnt",
            annotation_position="top right",
        )
        fig_hist.update_layout(xaxis_title="Waktu pengiriman (menit)", yaxis_title="Jumlah pesanan", margin=dict(t=45, b=20))
        st.plotly_chart(
            fig_hist,
            width="stretch",
            alt=f"Distribusi waktu pengiriman berpusat di rata-rata {avg_time:.1f} menit",
        )

    with c2:
        city_agg = (
            filtered.groupby("City", as_index=False)
            .agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"), mean_dist=("distance_km", "mean"))
            .sort_values("mean_time", ascending=True)
        )
        fig_city = px.bar(
            city_agg,
            x="mean_time",
            y="City",
            orientation="h",
            text=city_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="City",
            color_discrete_map={"Urban": TEAL, "Unknown": MUTED, "Metropolitian": BLUE, "Semi-Urban": PRIMARY},
            title="Rata-rata waktu kirim per tipe kota",
            hover_data={"orders": ":,", "mean_dist": ":.2f"},
        )
        fig_city.update_layout(showlegend=False, xaxis_title="Menit", yaxis_title="", xaxis_range=[0, city_agg["mean_time"].max() * 1.28], margin=dict(t=45, b=20, r=20))
        fig_city.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(
            fig_city,
            width="stretch",
            alt="Perbandingan rata-rata waktu kirim antar tipe kota; wilayah Semi-Urban jauh paling lambat",
        )

    c3, c4 = st.columns(2)
    with c3:
        dist_agg = (
            filtered.groupby("distance_bin", as_index=False)
            .agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
        )
        dist_agg["distance_bin"] = pd.Categorical(dist_agg["distance_bin"], categories=DIST_ORDER, ordered=True)
        dist_agg = dist_agg.sort_values("distance_bin")
        fig_dist = px.bar(
            dist_agg,
            x="distance_bin",
            y="mean_time",
            text=dist_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="mean_time",
            color_continuous_scale=["#0D9488", "#D97706", "#CB202D"],
            title="Rata-rata waktu kirim per kelompok jarak",
            hover_data={"orders": ":,"},
        )
        fig_dist.update_layout(coloraxis_showscale=False, xaxis_title="Jarak haversine", yaxis_title="Menit", margin=dict(t=45, b=20))
        fig_dist.update_traces(textposition="outside")
        st.plotly_chart(
            fig_dist,
            width="stretch",
            alt="Waktu kirim meningkat konsisten seiring bertambahnya jarak pengiriman",
        )

    with c4:
        ord_agg = (
            filtered.groupby("Type_of_order", as_index=False)
            .agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
            .sort_values("mean_time", ascending=False)
        )
        fig_ord = px.bar(
            ord_agg,
            x="Type_of_order",
            y="mean_time",
            text=ord_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color_discrete_sequence=[SECONDARY],
            title="Rata-rata waktu kirim per tipe pesanan",
            hover_data={"orders": ":,"},
        )
        fig_ord.update_layout(xaxis_title="Tipe pesanan", yaxis_title="Menit", yaxis_range=[0, max(35, ord_agg["mean_time"].max() + 6)], margin=dict(t=45, b=20))
        fig_ord.update_traces(textposition="outside")
        st.plotly_chart(
            fig_ord,
            width="stretch",
            alt="Durasi kirim antar tipe pesanan hampir sama di sekitar 26 menit",
        )

# ---------------------------------------------------------------------
# TAB 2: KONDISI EKSTERNAL
# ---------------------------------------------------------------------
with tab_ext:
    st.subheader("Pengaruh lalu lintas, cuaca, dan hari festival")
    e1, e2, e3 = st.columns([1.05, 1.2, 0.8])

    with e1:
        t_df = filtered[filtered["Road_traffic_density"] != "Unknown"]
        if not t_df.empty:
            t_agg = t_df.groupby("Road_traffic_density", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
            t_order = [x for x in ["Low", "Medium", "High", "Jam"] if x in t_agg["Road_traffic_density"].values]
            t_agg["Road_traffic_density"] = pd.Categorical(t_agg["Road_traffic_density"], categories=t_order, ordered=True)
            t_agg = t_agg.sort_values("Road_traffic_density")
            fig_t = px.bar(
                t_agg, x="Road_traffic_density", y="mean_time",
                text=t_agg["mean_time"].map(lambda v: f"{v:.1f}"),
                color="Road_traffic_density",
                color_discrete_map={"Low": TEAL, "Medium": BLUE, "High": AMBER, "Jam": PRIMARY},
                title="Kepadatan lalu lintas",
                hover_data={"orders": ":,"},
            )
            fig_t.update_layout(showlegend=False, xaxis_title="", yaxis_title="Rata-rata menit", margin=dict(t=45, b=20))
            fig_t.update_traces(textposition="outside")
            st.plotly_chart(fig_t, width="stretch", alt="Waktu pengiriman meningkat dari kondisi lalu lintas Low ke Jam")
        else:
            st.info("Tidak ada data lalu lintas terukur pada filter ini.")

    with e2:
        w_df = filtered[filtered["Weather_conditions"] != "Unknown"]
        if not w_df.empty:
            w_agg = w_df.groupby("Weather_conditions", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count")).sort_values("mean_time")
            fig_w = px.bar(
                w_agg, x="mean_time", y="Weather_conditions", orientation="h",
                text=w_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
                color="mean_time", color_continuous_scale=["#0D9488", "#D97706", "#CB202D"],
                title="Kondisi cuaca",
                hover_data={"orders": ":,"},
            )
            fig_w.update_layout(coloraxis_showscale=False, xaxis_title="Rata-rata menit", yaxis_title="", xaxis_range=[0, w_agg["mean_time"].max() * 1.32], margin=dict(t=45, b=20, r=20))
            fig_w.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig_w, width="stretch", alt="Cuaca Cloudy dan Fog paling lambat dibanding kondisi Sunny")
        else:
            st.info("Tidak ada data cuaca terukur pada filter ini.")

    with e3:
        f_agg = filtered.groupby("Festival", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
        fig_f = px.bar(
            f_agg, x="Festival", y="mean_time",
            text=f_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="Festival", color_discrete_map={"No": SECONDARY, "Yes": PRIMARY},
            title="Hari festival",
            hover_data={"orders": ":,"},
        )
        fig_f.update_layout(showlegend=False, xaxis_title="", yaxis_title="Rata-rata menit", yaxis_range=[0, max(54, f_agg["mean_time"].max() + 8)], margin=dict(t=45, b=20))
        fig_f.update_traces(textposition="outside")
        st.plotly_chart(fig_f, width="stretch", alt="Hari festival memperlambat waktu kirim secara drastis dibanding hari biasa")

    # Heatmap interaksi Cuaca x Lalu lintas
    tw_df = filtered[(filtered["Weather_conditions"] != "Unknown") & (filtered["Road_traffic_density"] != "Unknown")]
    if not tw_df.empty:
        piv_tw = tw_df.pivot_table(index="Weather_conditions", columns="Road_traffic_density", values="Time_taken (min)", aggfunc="mean")
        cols_keep = [c for c in ["Low", "Medium", "High", "Jam"] if c in piv_tw.columns]
        piv_tw = piv_tw[cols_keep]
        fig_hm = px.imshow(
            piv_tw.round(1),
            text_auto=True,
            color_continuous_scale="YlOrRd",
            aspect="auto",
            title="Interaksi cuaca × kepadatan lalu lintas (rata-rata menit)",
            labels=dict(x="Kepadatan lalu lintas", y="Kondisi cuaca", color="Menit"),
        )
        fig_hm.update_layout(margin=dict(t=45, b=20))
        st.plotly_chart(fig_hm, width="stretch", alt="Heatmap kombinasi cuaca dan lalu lintas menunjukkan waktu terlama pada Fog atau Cloudy saat Jam")

# ---------------------------------------------------------------------
# TAB 3: POLA WAKTU
# ---------------------------------------------------------------------
with tab_time:
    st.subheader("Volume pesanan dan durasi kirim berdasarkan jam & hari")
    hr_agg = (
        filtered.groupby("order_hour", as_index=False)
        .agg(orders=("ID", "count"), mean_time=("Time_taken (min)", "mean"))
        .sort_values("order_hour")
    )
    fig_hr = go.Figure()
    fig_hr.add_trace(go.Bar(
        x=hr_agg["order_hour"], y=hr_agg["orders"],
        name="Volume pesanan", marker_color="#CBD5E1", yaxis="y1",
    ))
    fig_hr.add_trace(go.Scatter(
        x=hr_agg["order_hour"], y=hr_agg["mean_time"],
        name="Rata-rata waktu (mnt)", mode="lines+markers",
        line=dict(color=PRIMARY, width=3), marker=dict(size=7), yaxis="y2",
    ))
    fig_hr.update_layout(
        title="Volume pesanan dan rata-rata waktu kirim per jam",
        xaxis=dict(title="Jam pemesanan (0 = 00:00)", tickmode="linear"),
        yaxis=dict(title="Jumlah pesanan"),
        yaxis2=dict(title="Rata-rata waktu (menit)", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=55, b=25),
    )
    st.plotly_chart(fig_hr, width="stretch", alt="Volume melonjak pukul 17 sampai 23 dengan waktu kirim paling lambat pukul 19 sampai 21")

    t1, t2 = st.columns(2)
    with t1:
        day_agg = filtered.groupby("order_day", as_index=False).agg(orders=("ID", "count"), mean_time=("Time_taken (min)", "mean"))
        day_agg["order_day"] = pd.Categorical(day_agg["order_day"], categories=DAY_ORDER, ordered=True)
        day_agg = day_agg.sort_values("order_day")
        fig_day = px.bar(
            day_agg, x="order_day", y="mean_time",
            text=day_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="orders", color_continuous_scale=["#94A3B8", "#2563EB", "#CB202D"],
            title="Rata-rata waktu kirim per hari (warna = volume)",
            hover_data={"orders": ":,"},
        )
        fig_day.update_layout(xaxis_title="", yaxis_title="Menit", margin=dict(t=45, b=20))
        fig_day.update_traces(textposition="outside")
        st.plotly_chart(fig_day, width="stretch", alt="Hari Rabu dan Jumat mencatat rata-rata waktu dan volume paling tinggi")

    with t2:
        piv_dh = filtered.pivot_table(index="order_day", columns="time_slot", values="Time_taken (min)", aggfunc="mean")
        r_keep = [d for d in DAY_ORDER if d in piv_dh.index]
        c_keep = [s for s in SLOT_ORDER if s in piv_dh.columns]
        piv_dh = piv_dh.loc[r_keep, c_keep]
        fig_dh = px.imshow(
            piv_dh.round(1), text_auto=True, color_continuous_scale="YlOrRd", aspect="auto",
            title="Rata-rata waktu kirim: hari × slot waktu",
            labels=dict(x="Slot waktu", y="Hari", color="Menit"),
        )
        fig_dh.update_layout(margin=dict(t=45, b=20))
        st.plotly_chart(fig_dh, width="stretch", alt="Slot malam pukul 18 sampai 21 konsisten menjadi jam paling lambat setiap hari")

# ---------------------------------------------------------------------
# TAB 4: KURIR & ARMADA
# ---------------------------------------------------------------------
with tab_fleet:
    st.subheader("Peran profil kurir dan armada pengiriman")
    f1, f2 = st.columns(2)
    with f1:
        md_agg = filtered.groupby("multiple_deliveries", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
        md_agg["label"] = md_agg["multiple_deliveries"].astype(str)
        fig_md = px.bar(
            md_agg, x="label", y="mean_time",
            text=md_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="label",
            color_discrete_map={"0": TEAL, "1": BLUE, "2": AMBER, "3": PRIMARY},
            title="Dampak multiple deliveries per perjalanan",
            hover_data={"orders": ":,"},
        )
        fig_md.update_layout(showlegend=False, xaxis_title="Jumlah trip tambahan (0 = tunggal)", yaxis_title="Menit", margin=dict(t=45, b=20))
        fig_md.update_traces(textposition="outside")
        st.plotly_chart(fig_md, width="stretch", alt="Menambah pengiriman ganda hingga 2 atau 3 trip menggandakan waktu pengiriman")

    with f2:
        vc_agg = filtered.groupby("Vehicle_condition", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count"))
        vc_agg["label"] = vc_agg["Vehicle_condition"].astype(str)
        fig_vc = px.bar(
            vc_agg, x="label", y="mean_time",
            text=vc_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="label",
            color_discrete_map={"0": PRIMARY, "1": TEAL, "2": BLUE, "3": MUTED},
            title="Rata-rata waktu kirim menurut kondisi kendaraan",
            hover_data={"orders": ":,"},
        )
        fig_vc.update_layout(showlegend=False, xaxis_title="Skor kondisi (0 = terburuk, 3 = missing data cuaca/traffic)", yaxis_title="Menit", margin=dict(t=45, b=20))
        fig_vc.update_traces(textposition="outside")
        st.plotly_chart(fig_vc, width="stretch", alt="Kendaraan kondisi 0 jauh lebih lambat dibanding kondisi 1 dan 2")

    f3, f4 = st.columns(2)
    with f3:
        veh_agg = filtered.groupby("Type_of_vehicle", as_index=False).agg(mean_time=("Time_taken (min)", "mean"), orders=("ID", "count")).sort_values("mean_time")
        fig_veh = px.bar(
            veh_agg, x="Type_of_vehicle", y="mean_time",
            text=veh_agg["mean_time"].map(lambda v: f"{v:.1f} mnt"),
            color="Type_of_vehicle", color_discrete_sequence=[TEAL, BLUE, MUTED, PRIMARY],
            title="Rata-rata waktu kirim menurut tipe kendaraan",
            hover_data={"orders": ":,"},
        )
        fig_veh.update_layout(showlegend=False, xaxis_title="", yaxis_title="Menit", margin=dict(t=45, b=20))
        fig_veh.update_traces(textposition="outside")
        st.plotly_chart(fig_veh, width="stretch", alt="Scooter dan electric scooter lebih cepat daripada motorcycle")

    with f4:
        prof = filtered.copy()
        prof["age_bin"] = pd.cut(prof["Delivery_person_Age"], bins=[19, 25, 30, 35, 40], labels=["20–25", "26–30", "31–35", "36–39"])
        prof["rating_bin"] = pd.cut(prof["Delivery_person_Ratings"], bins=[0, 4.0, 4.5, 4.8, 5.1], labels=["≤4.0", "4.1–4.5", "4.6–4.8", "4.9–5.0"])
        piv_ar = prof.pivot_table(index="rating_bin", columns="age_bin", values="Time_taken (min)", aggfunc="mean", observed=False)
        fig_ar = px.imshow(
            piv_ar.round(1), text_auto=True, color_continuous_scale="RdYlGn_r", aspect="auto",
            title="Rata-rata waktu: rating × usia kurir",
            labels=dict(x="Usia (tahun)", y="Rating", color="Menit"),
        )
        fig_ar.update_layout(margin=dict(t=45, b=20))
        fig_ar.update_yaxes(autorange=True)
        st.plotly_chart(fig_ar, width="stretch", alt="Kurir berusia muda dengan rating tinggi mencatat durasi pengiriman tercepat")

# ---------------------------------------------------------------------
# TAB 5: PETA PENGIRIMAN
# ---------------------------------------------------------------------
with tab_map:
    st.subheader("Sebaran 22 kota pengiriman di India")
    st.caption("Hanya baris dengan koordinat restoran valid (`valid_coords = True`) yang ditampilkan pada peta; titik `(0, 0)` dikecualikan.")

    geo_valid = filtered[filtered["valid_coords"]]
    if geo_valid.empty:
        st.info("Tidak ada baris berkoordinat valid pada filter ini.")
    else:
        city_geo = (
            geo_valid.groupby("city_code", as_index=False)
            .agg(
                lat=("Restaurant_latitude", "median"),
                lon=("Restaurant_longitude", "median"),
                orders=("ID", "count"),
                mean_time=("Time_taken (min)", "mean"),
                mean_dist=("distance_km", "mean"),
                avg_rating=("Delivery_person_Ratings", "mean"),
            )
            .sort_values("mean_time", ascending=False)
        )
        fig_map = px.scatter_map(
            city_geo,
            lat="lat",
            lon="lon",
            size="orders",
            color="mean_time",
            hover_name="city_code",
            hover_data={"orders": ":,", "mean_time": ":.1f", "mean_dist": ":.2f", "avg_rating": ":.2f", "lat": False, "lon": False},
            color_continuous_scale="YlOrRd",
            size_max=28,
            zoom=3.8,
            center={"lat": 20.5, "lon": 79.0},
            map_style="carto-positron",
            title="Lokasi kota pengiriman (ukuran = volume, warna = rata-rata menit)",
        )
        fig_map.update_layout(margin=dict(t=45, b=10, l=0, r=0), height=480)
        st.plotly_chart(
            fig_map,
            width="stretch",
            alt="Peta sebaran 22 kota pengiriman Zomato di India berdasarkan volume dan rata-rata waktu kirim",
        )

        st.dataframe(
            city_geo.rename(columns={
                "city_code": "Kode Kota",
                "orders": "Pesanan",
                "mean_time": "Rata-rata Waktu (mnt)",
                "mean_dist": "Rata-rata Jarak (km)",
                "avg_rating": "Rata-rata Rating",
            })[["Kode Kota", "Pesanan", "Rata-rata Waktu (mnt)", "Rata-rata Jarak (km)", "Rata-rata Rating"]],
            hide_index=True,
            width="stretch",
            column_config={
                "Pesanan": st.column_config.NumberColumn(format="%d"),
                "Rata-rata Waktu (mnt)": st.column_config.NumberColumn(format="%.2f"),
                "Rata-rata Jarak (km)": st.column_config.NumberColumn(format="%.2f"),
                "Rata-rata Rating": st.column_config.NumberColumn(format="%.2f"),
            },
            alt="Tabel ringkasan volume, rata-rata waktu, jarak, dan rating per kode kota",
        )

# ---------------------------------------------------------------------
# TAB 6: MODEL PREDIKSI & SIMULATOR
# ---------------------------------------------------------------------
with tab_ml:
    st.subheader("Evaluasi model regresi dan simulator estimasi waktu antar")

    if not metrics_df.empty and not fi_df.empty:
        m1, m2 = st.columns([1.05, 1.3])
        with m1:
            st.markdown("**Perbandingan performa pada data uji (20%)**")
            metrics_disp = metrics_df.rename(columns={
                "MAE (menit)": "MAE",
                "RMSE (menit)": "RMSE",
                "R2": "R²",
            })
            st.dataframe(
                metrics_disp,
                hide_index=True,
                width="stretch",
                column_config={
                    "MAE": st.column_config.NumberColumn(format="%.2f"),
                    "RMSE": st.column_config.NumberColumn(format="%.2f"),
                    "R²": st.column_config.NumberColumn(format="%.3f"),
                },
                alt="Tabel perbandingan MAE, RMSE, dan R2 antara Linear Regression dan Random Forest",
            )
            st.caption("Model **Random Forest** jauh mengungguli baseline linear karena mampu menangkap interaksi non-linear antar cuaca, lalu lintas, jarak, dan *multiple deliveries*.")

        with m2:
            fi_plot = fi_df.sort_values("Importance", ascending=True).copy()
            fi_plot["Persen"] = fi_plot["Importance"] * 100
            fig_fi = px.bar(
                fi_plot, x="Persen", y="Feature", orientation="h",
                text=fi_plot["Persen"].map(lambda v: f"{v:.1f}%"),
                color="Persen", color_continuous_scale=["#94A3B8", "#2563EB", "#CB202D"],
                title="Kontribusi fitur — Random Forest Regressor",
            )
            fig_fi.update_layout(coloraxis_showscale=False, xaxis_title="Tingkat kepentingan (%)", yaxis_title="", xaxis_range=[0, fi_plot["Persen"].max() * 1.28], margin=dict(t=45, b=20, r=20))
            fig_fi.update_traces(textposition="outside", cliponaxis=False)
            st.plotly_chart(fig_fi, width="stretch", alt="Grafik feature importance menunjukkan faktor utama prediksi waktu pengiriman")

    st.divider()
    st.markdown("### Simulator estimasi waktu pengiriman")
    st.caption("Atur skenario pengiriman di bawah ini untuk melihat estimasi durasi dari model Random Forest yang dilatih pada data bersih.")

    with st.form("simulator_form", border=True):
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_dist = st.slider("Jarak pengiriman (km)", 1.5, 21.0, 9.0, 0.5, key="sim_dist")
            sim_hour = st.slider("Jam pemesanan", 0, 23, 20, key="sim_hour")
            sim_prep = st.select_slider("Waktu persiapan restoran (menit)", options=[5, 10, 15], value=10, key="sim_prep")
            sim_age = st.slider("Usia kurir (tahun)", 20, 39, 28, key="sim_age")
        with s2:
            sim_rating = st.slider("Rating kurir", 2.5, 5.0, 4.7, 0.1, key="sim_rating")
            sim_vc = st.segmented_control("Kondisi kendaraan", options=[0, 1, 2], default=1, help="0 = Buruk, 1 = Sedang, 2 = Baik", key="sim_vc")
            sim_multi = st.segmented_control("Multiple deliveries", options=[0, 1, 2, 3], default=0, key="sim_multi")
            sim_fest = st.segmented_control("Hari festival?", options=["No", "Yes"], default="No", key="sim_fest")
        with s3:
            sim_traffic = st.selectbox("Kepadatan lalu lintas", options=["Low", "Medium", "High", "Jam"], index=3, key="sim_traffic")
            sim_weather = st.selectbox("Kondisi cuaca", options=["Sunny", "Windy", "Sandstorms", "Stormy", "Cloudy", "Fog"], index=5, key="sim_weather")
            sim_city = st.selectbox("Tipe kota", options=["Urban", "Metropolitian", "Semi-Urban"], index=1, key="sim_city")
            sim_veh = st.selectbox("Tipe kendaraan", options=["scooter", "electric_scooter", "motorcycle"], index=2, key="sim_veh")
            sim_order = st.selectbox("Tipe pesanan", options=["Snack", "Meal", "Drinks", "Buffet"], index=1, key="sim_order")

        submitted = st.form_submit_button("Hitung estimasi waktu antar", type="primary", icon=":material/calculate:", width="stretch", key="sim_submit")

    if submitted or "sim_last_pred" not in st.session_state:
        sim_model = train_simulator_model(MAIN_DATA_PATH)
        inp = pd.DataFrame([{
            "Delivery_person_Age": sim_age,
            "Delivery_person_Ratings": sim_rating,
            "distance_km": sim_dist,
            "prep_time_min": sim_prep,
            "Vehicle_condition": sim_vc if sim_vc is not None else 1,
            "multiple_deliveries": sim_multi if sim_multi is not None else 0,
            "order_hour": sim_hour,
            "Weather_conditions": sim_weather,
            "Road_traffic_density": sim_traffic,
            "Type_of_order": sim_order,
            "Type_of_vehicle": sim_veh,
            "Festival": sim_fest if sim_fest is not None else "No",
            "City": sim_city,
        }])
        pred_min = float(sim_model.predict(inp)[0])
        st.session_state["sim_last_pred"] = pred_min

    pred_val = st.session_state["sim_last_pred"]
    if pred_val > 35:
        status_label = "Berisiko terlambat tinggi (> 35 menit)"
        st.error(f"Estimasi waktu pengiriman: **{pred_val:.1f} menit** — {status_label}. Pertimbangkan menambah buffer ETA atau menghindari batching ganda.", icon=":material/warning:", title="Hasil simulasi")
    elif pred_val > 25:
        status_label = "Durasi sedang (25–35 menit)"
        st.warning(f"Estimasi waktu pengiriman: **{pred_val:.1f} menit** — {status_label}.", icon=":material/schedule:", title="Hasil simulasi")
    else:
        status_label = "Pengiriman cepat (≤ 25 menit)"
        st.success(f"Estimasi waktu pengiriman: **{pred_val:.1f} menit** — {status_label}.", icon=":material/check_circle:", title="Hasil simulasi")

# ---------------------------------------------------------------------
# TAB 7: INSIGHT & REKOMENDASI
# ---------------------------------------------------------------------
with tab_ins:
    st.subheader("Ringkasan insight utama & rekomendasi operasional")
    i1, i2 = st.columns(2)
    with i1:
        with st.container(border=True):
            st.markdown("#### :material/analytics: Temuan utama (berbasis seluruh data bersih)")
            st.markdown("""
            - **Hari Festival** menjadi pemicu lonjakan tunggal terbesar: rata-rata **45,5 menit** dibanding **25,9 menit** pada hari normal (**+19,6 menit**).
            - **Lalu lintas `Jam`** menambah rata-rata **+9,9 menit** dibanding `Low` (**31,2** vs **21,3 menit**).
            - **Cuaca `Cloudy` & `Fog`** paling lambat (**28,9 menit**), bahkan lebih lambat dari `Stormy` (**25,9 menit**), sementara `Sunny` tercepat (**21,9 menit**).
            - **Jam makan malam (19:00–21:59)** paling lambat (**~31 menit**); pukul **22:00–23:59** volume tetap tinggi tetapi durasi turun ke **~22,5–23,2 menit** karena kemacetan mereda.
            - ***Multiple deliveries*** menggandakan waktu kirim: **22,9 menit** (0 trip tambahan) → **40,5 menit** (2 trip) → **47,8 menit** (3 trip).
            - **Wilayah `Semi-Urban`** paling kritis (**49,7 menit** vs `Metropolitian` **27,3 menit** dan `Urban` **23,0 menit**).
            - **`Type_of_order`** dan **`prep_time_min`** hampir tidak memengaruhi total waktu pengiriman.
            """)
    with i2:
        with st.container(border=True):
            st.markdown("#### :material/recommend: Rekomendasi operasional")
            st.markdown("""
            1. **Batasi *batching* pesanan** maksimal 1 pengiriman tambahan pada jam sibuk (19:00–21:59), kondisi lalu lintas `Jam`, dan cuaca `Fog`/`Cloudy`.
            2. **Terapkan ETA dinamis & insentif shift** — tambahkan buffer ETA pada hari Festival (+15–20 menit) dan area `Semi-Urban`, serta optimalkan jumlah kurir pada pukul 18:00–21:59.
            3. **Prioritaskan pemeliharaan kendaraan** dengan skor kondisi `0` karena berdampak ~5–6 menit lebih lambat dibanding kondisi `1–2`.
            4. **Optimasi penempatan armada & pelatihan** — utamakan `scooter`/`electric_scooter` di koridor padat dan berikan pendampingan bagi kurir dengan rating ≤ 4,0.
            """)

    with st.container(border=True):
        st.markdown("#### :material/info: Catatan kualitas & keterbatasan data")
        st.markdown("""
        - **91 baris anomali** (`Age = 15, Rating = 1.0` dan `Age = 50, Rating = 6.0`) dihapus sebelum analisis; seluruh **missing value Age & Rating** berhasil dipulihkan dari median masing-masing `Delivery_person_ID`.
        - Kolom `Time_Orderd` & `Time_Order_picked` memuat **pecahan hari Excel** dan format `24:xx:xx`; seluruhnya telah dikonversi sehingga menghasilkan `prep_time_min` tepat 5, 10, atau 15 menit.
        - **3.630 baris** pasca-cleaning memiliki koordinat restoran `(0, 0)` dan dikecualikan dari peta geografis (`valid_coords = False`), namun jarak *haversine*-nya tetap valid untuk pemodelan.
        - Selisih lintang dan bujur bernilai identik (pola diskret/generatif), sehingga `distance_km` berperan sebagai proksi jarak garis lurus, bukan jarak rute jalan sebenarnya.
        """)
