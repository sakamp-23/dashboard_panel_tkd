import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import statsmodels.api as sm

try:
    from linearmodels.panel import PooledOLS, PanelOLS, RandomEffects
    LINEARMODELS_AVAILABLE = True
except ImportError:
    LINEARMODELS_AVAILABLE = False


# =========================
# KONFIGURASI HALAMAN
# =========================
st.set_page_config(
    page_title="Dashboard Panel TKD dan Kemiskinan",
    layout="wide"
)


# =========================
# FUNGSI BACA DATA
# =========================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file, sep=";", engine="python")
    df.columns = df.columns.str.strip()

    required_cols = [
        "ID", "Kabupaten", "Tahun",
        "DBH", "DAU", "DAK_Fisik", "DAK_Non_Fisik",
        "Dana_Desa", "DID", "Kemiskinan"
    ]

    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        st.error(f"Kolom berikut tidak ditemukan dalam data: {missing_cols}")
        st.stop()

    numeric_cols = [
        "Tahun", "DBH", "DAU", "DAK_Fisik", "DAK_Non_Fisik",
        "Dana_Desa", "DID", "Kemiskinan"
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Total_TKD"] = (
        df["DBH"]
        + df["DAU"]
        + df["DAK_Fisik"]
        + df["DAK_Non_Fisik"]
        + df["Dana_Desa"]
        + df["DID"]
    )

    return df


# =========================
# FUNGSI STATUS PANEL
# =========================
def check_panel_status(df):
    n_kabupaten = df["Kabupaten"].nunique()
    n_tahun = df["Tahun"].nunique()
    expected_obs = n_kabupaten * n_tahun

    unique_obs = df[["Kabupaten", "Tahun"]].drop_duplicates().shape[0]
    duplicate_obs = df.duplicated(subset=["Kabupaten", "Tahun"]).sum()

    if duplicate_obs > 0:
        return "Ada Duplikasi", expected_obs, unique_obs, duplicate_obs

    if unique_obs == expected_obs:
        return "Balanced Panel", expected_obs, unique_obs, duplicate_obs

    return "Unbalanced Panel", expected_obs, unique_obs, duplicate_obs


# =========================
# FUNGSI ESTIMASI MODEL
# =========================
def get_cov_kwargs(cov_option):
    if cov_option == "Unadjusted":
        return {}

    if cov_option == "Robust":
        return {"cov_type": "robust"}

    if cov_option == "Clustered by Kabupaten":
        return {
            "cov_type": "clustered",
            "cluster_entity": True
        }

    if cov_option == "Clustered by Tahun":
        return {
            "cov_type": "clustered",
            "cluster_time": True
        }

    if cov_option == "Clustered by Kabupaten dan Tahun":
        return {
            "cov_type": "clustered",
            "cluster_entity": True,
            "cluster_time": True
        }

    return {}


def estimate_panel_model(df_input, dependent_var, independent_vars, model_type, cov_option):
    df_model = df_input[
        ["Kabupaten", "Tahun", dependent_var] + independent_vars
    ].dropna().copy()

    df_model = df_model.sort_values(["Kabupaten", "Tahun"])
    df_model = df_model.set_index(["Kabupaten", "Tahun"])

    y = df_model[dependent_var]
    X = df_model[independent_vars]
    X = sm.add_constant(X, has_constant="add")

    cov_kwargs = get_cov_kwargs(cov_option)

    if model_type == "CEM / Pooled OLS":
        model = PooledOLS(y, X)
        result = model.fit(**cov_kwargs)

    elif model_type == "FEM - Entity Effect":
        model = PanelOLS(
            y,
            X,
            entity_effects=True,
            time_effects=False
        )
        result = model.fit(**cov_kwargs)

    elif model_type == "FEM - Time Effect":
        model = PanelOLS(
            y,
            X,
            entity_effects=False,
            time_effects=True
        )
        result = model.fit(**cov_kwargs)

    elif model_type == "FEM - Two Way Effect":
        model = PanelOLS(
            y,
            X,
            entity_effects=True,
            time_effects=True
        )
        result = model.fit(**cov_kwargs)

    elif model_type == "REM / Random Effects":
        model = RandomEffects(y, X)
        result = model.fit(**cov_kwargs)

    else:
        raise ValueError("Jenis model tidak dikenali.")

    return result, df_model


def make_coef_table(result):
    conf_int = result.conf_int()

    coef_table = pd.DataFrame({
        "Variabel": result.params.index,
        "Koefisien": result.params.values,
        "Std. Error": result.std_errors.values,
        "t-Statistic": result.tstats.values,
        "P-Value": result.pvalues.values,
        "CI Lower": conf_int.iloc[:, 0].values,
        "CI Upper": conf_int.iloc[:, 1].values
    })

    coef_table["Signifikan 5%"] = np.where(
        coef_table["P-Value"] < 0.05,
        "Ya",
        "Tidak"
    )

    return coef_table


def get_model_metrics(result):
    residuals = result.resids
    root_mse = np.sqrt(np.mean(np.square(residuals)))

    metrics = {
        "Observasi": result.nobs,
        "R-squared": getattr(result, "rsquared", np.nan),
        "R-squared Within": getattr(result, "rsquared_within", np.nan),
        "R-squared Between": getattr(result, "rsquared_between", np.nan),
        "R-squared Overall": getattr(result, "rsquared_overall", np.nan),
        "Root MSE": root_mse
    }

    return metrics


def build_equation(result, dependent_var, model_type):
    params = result.params

    equation = f"{dependent_var} = "

    terms = []

    for var, coef in params.items():
        if var == "const":
            terms.append(f"{coef:.4f}")
        else:
            sign = "+" if coef >= 0 else "-"
            terms.append(f"{sign} {abs(coef):.4f}({var})")

    equation += " ".join(terms)

    if model_type == "FEM - Entity Effect":
        equation += " + μᵢ + εᵢₜ"
    elif model_type == "FEM - Time Effect":
        equation += " + λₜ + εᵢₜ"
    elif model_type == "FEM - Two Way Effect":
        equation += " + μᵢ + λₜ + εᵢₜ"
    else:
        equation += " + εᵢₜ"

    return equation


def get_effect_count(df_model, model_type):
    n_entity = df_model.index.get_level_values("Kabupaten").nunique()
    n_time = df_model.index.get_level_values("Tahun").nunique()

    effect_count = 0

    if model_type in ["FEM - Entity Effect", "FEM - Two Way Effect"]:
        effect_count += max(n_entity - 1, 0)

    if model_type in ["FEM - Time Effect", "FEM - Two Way Effect"]:
        effect_count += max(n_time - 1, 0)

    return effect_count


# =========================
# LOAD DATA
# =========================
st.sidebar.title("Pengaturan Dashboard")

uploaded_file = st.sidebar.file_uploader(
    "Upload file Data TKD",
    type=["csv"]
)

if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    df = load_data("Data TKD.csv")


# =========================
# DAFTAR KOLOM
# =========================
tkd_cols = [
    "DBH", "DAU", "DAK_Fisik",
    "DAK_Non_Fisik", "Dana_Desa", "DID"
]

analysis_cols = [
    "Kemiskinan", "Total_TKD",
    "DBH", "DAU", "DAK_Fisik",
    "DAK_Non_Fisik", "Dana_Desa", "DID"
]

numeric_analysis_cols = [
    "Kemiskinan", "Total_TKD",
    "DBH", "DAU", "DAK_Fisik",
    "DAK_Non_Fisik", "Dana_Desa", "DID"
]


# =========================
# SIDEBAR MENU
# =========================
menu = st.sidebar.radio(
    "Pilih Menu",
    [
        "Overview",
        "Eksplorasi Data",
        "Estimasi Model"
    ]
)


# =========================
# SIDEBAR FILTER
# =========================
kabupaten_options = sorted(df["Kabupaten"].dropna().unique())
tahun_min = int(df["Tahun"].min())
tahun_max = int(df["Tahun"].max())

selected_kabupaten = st.sidebar.multiselect(
    "Pilih Kabupaten",
    options=kabupaten_options,
    default=kabupaten_options
)

selected_tahun = st.sidebar.slider(
    "Pilih Rentang Tahun",
    min_value=tahun_min,
    max_value=tahun_max,
    value=(tahun_min, tahun_max)
)

df_filtered = df[
    (df["Kabupaten"].isin(selected_kabupaten))
    & (df["Tahun"].between(selected_tahun[0], selected_tahun[1]))
].copy()

if df_filtered.empty:
    st.warning("Data kosong. Ubah filter kabupaten atau tahun.")
    st.stop()


# =========================
# HALAMAN OVERVIEW
# =========================
if menu == "Overview":

    st.title("Dashboard Panel TKD dan Kemiskinan")
    st.caption("Tahap 1: Overview data panel Kabupaten–Tahun")

    panel_status, expected_obs, unique_obs, duplicate_obs = check_panel_status(df)

    total_kabupaten = df["Kabupaten"].nunique()
    total_observasi = df.shape[0]
    rata_kemiskinan = df_filtered["Kemiskinan"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Jumlah Kabupaten", f"{total_kabupaten}")

    with col2:
        st.metric("Periode Tahun", f"{tahun_min}–{tahun_max}")

    with col3:
        st.metric("Total Observasi", f"{total_observasi}")

    with col4:
        st.metric("Status Panel", panel_status)

    with col5:
        st.metric("Rata-rata Kemiskinan", f"{rata_kemiskinan:.2f}%")

    st.divider()

    with st.expander("Lihat Ringkasan Struktur Data Panel"):
        st.write(f"Jumlah observasi seharusnya: **{expected_obs}**")
        st.write(f"Jumlah kombinasi unik Kabupaten–Tahun: **{unique_obs}**")
        st.write(f"Jumlah duplikasi Kabupaten–Tahun: **{duplicate_obs}**")
        st.write(f"Jumlah missing value: **{df.isna().sum().sum()}**")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

    st.subheader("Tren Kemiskinan dan Total TKD")

    left_col, right_col = st.columns(2)

    with left_col:
        fig_kemiskinan = px.line(
            df_filtered,
            x="Tahun",
            y="Kemiskinan",
            color="Kabupaten",
            markers=True,
            title="Tren Tingkat Kemiskinan per Kabupaten"
        )
        st.plotly_chart(fig_kemiskinan, use_container_width=True)

    with right_col:
        fig_tkd = px.line(
            df_filtered,
            x="Tahun",
            y="Total_TKD",
            color="Kabupaten",
            markers=True,
            title="Tren Total TKD per Kabupaten"
        )
        st.plotly_chart(fig_tkd, use_container_width=True)

    st.subheader("Komposisi TKD Tahun Terakhir dalam Filter")

    latest_year = int(df_filtered["Tahun"].max())
    df_latest = df_filtered[df_filtered["Tahun"] == latest_year].copy()

    df_melt = df_latest.melt(
        id_vars=["Kabupaten", "Tahun"],
        value_vars=tkd_cols,
        var_name="Komponen_TKD",
        value_name="Nilai"
    )

    fig_komposisi = px.bar(
        df_melt,
        x="Kabupaten",
        y="Nilai",
        color="Komponen_TKD",
        title=f"Komposisi TKD per Kabupaten Tahun {latest_year}",
        barmode="stack"
    )
    st.plotly_chart(fig_komposisi, use_container_width=True)

    st.subheader("Perubahan Kemiskinan Awal–Akhir Periode Filter")

    df_sorted = df_filtered.sort_values(["Kabupaten", "Tahun"])

    df_delta = (
        df_sorted
        .groupby("Kabupaten")
        .agg(
            Tahun_Awal=("Tahun", "first"),
            Tahun_Akhir=("Tahun", "last"),
            Kemiskinan_Awal=("Kemiskinan", "first"),
            Kemiskinan_Akhir=("Kemiskinan", "last"),
            Total_TKD_Rata_Rata=("Total_TKD", "mean")
        )
        .reset_index()
    )

    df_delta["Perubahan_Kemiskinan"] = (
        df_delta["Kemiskinan_Akhir"] - df_delta["Kemiskinan_Awal"]
    )

    fig_delta = px.bar(
        df_delta,
        x="Kabupaten",
        y="Perubahan_Kemiskinan",
        title="Perubahan Tingkat Kemiskinan dari Tahun Awal ke Tahun Akhir",
        text="Perubahan_Kemiskinan"
    )
    fig_delta.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    st.plotly_chart(fig_delta, use_container_width=True)

    st.subheader("Tabel Ringkasan Tahun Terakhir")

    summary_latest = df_latest[
        [
            "Kabupaten", "Tahun", "Kemiskinan",
            "DBH", "DAU", "DAK_Fisik", "DAK_Non_Fisik",
            "Dana_Desa", "DID", "Total_TKD"
        ]
    ].sort_values("Kabupaten")

    st.dataframe(
        summary_latest,
        use_container_width=True,
        hide_index=True
    )


# =========================
# HALAMAN EKSPLORASI DATA
# =========================
elif menu == "Eksplorasi Data":

    st.title("Eksplorasi Data Panel")
    st.caption("Membaca pola variabel sebelum masuk ke estimasi model panel.")

    st.subheader("Pilih Variabel yang Dianalisis")

    selected_variable = st.selectbox(
        "Variabel utama",
        options=analysis_cols,
        index=0
    )

    col_info1, col_info2, col_info3, col_info4 = st.columns(4)

    with col_info1:
        st.metric(
            f"Rata-rata {selected_variable}",
            f"{df_filtered[selected_variable].mean():,.2f}"
        )

    with col_info2:
        st.metric(
            f"Minimum {selected_variable}",
            f"{df_filtered[selected_variable].min():,.2f}"
        )

    with col_info3:
        st.metric(
            f"Maksimum {selected_variable}",
            f"{df_filtered[selected_variable].max():,.2f}"
        )

    with col_info4:
        st.metric(
            f"Standar Deviasi {selected_variable}",
            f"{df_filtered[selected_variable].std():,.2f}"
        )

    st.divider()

    st.subheader("Tren Variabel per Kabupaten")

    fig_trend = px.line(
        df_filtered.sort_values(["Kabupaten", "Tahun"]),
        x="Tahun",
        y=selected_variable,
        color="Kabupaten",
        markers=True,
        title=f"Tren {selected_variable} per Kabupaten"
    )
    st.plotly_chart(fig_trend, use_container_width=True)

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Sebaran Variabel per Kabupaten")

        fig_box = px.box(
            df_filtered,
            x="Kabupaten",
            y=selected_variable,
            points="all",
            title=f"Sebaran {selected_variable} per Kabupaten"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with right_col:
        st.subheader("Heatmap Kabupaten–Tahun")

        heatmap_data = df_filtered.pivot_table(
            index="Kabupaten",
            columns="Tahun",
            values=selected_variable,
            aggfunc="mean"
        )

        fig_heatmap = px.imshow(
            heatmap_data,
            text_auto=".2f",
            aspect="auto",
            title=f"Heatmap {selected_variable}"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

    st.divider()

    st.subheader("Hubungan Komponen TKD dengan Kemiskinan")

    selected_x = st.selectbox(
        "Pilih variabel TKD sebagai sumbu X",
        options=["Total_TKD"] + tkd_cols,
        index=0
    )

    fig_scatter = px.scatter(
        df_filtered,
        x=selected_x,
        y="Kemiskinan",
        color="Kabupaten",
        size="Tahun",
        hover_data=["Kabupaten", "Tahun"],
        title=f"Hubungan {selected_x} dengan Kemiskinan"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.info(
        "Scatter plot hanya menunjukkan hubungan visual. "
        "Arah hubungan belum dapat disimpulkan sebagai pengaruh kausal."
    )

    st.divider()

    st.subheader("Matriks Korelasi")

    corr_data = df_filtered[numeric_analysis_cols].corr()

    fig_corr = px.imshow(
        corr_data,
        text_auto=".2f",
        aspect="auto",
        title="Korelasi Antar Variabel"
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("Lihat Tabel Korelasi"):
        st.dataframe(corr_data, use_container_width=True)

    st.divider()

    st.subheader("Statistik Deskriptif")

    desc_all = df_filtered[numeric_analysis_cols].describe().T

    st.dataframe(
        desc_all,
        use_container_width=True
    )

    st.subheader("Rata-rata Variabel per Kabupaten")

    avg_by_kabupaten = (
        df_filtered
        .groupby("Kabupaten")[numeric_analysis_cols]
        .mean()
        .reset_index()
    )

    st.dataframe(
        avg_by_kabupaten,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Data Hasil Filter")

    st.dataframe(
        df_filtered.sort_values(["Kabupaten", "Tahun"]),
        use_container_width=True,
        hide_index=True
    )


# =========================
# HALAMAN ESTIMASI MODEL
# =========================
elif menu == "Estimasi Model":

    st.title("Estimasi Model Panel")
    st.caption("Menu ini digunakan untuk mengestimasi CEM/Pooled OLS, FEM, dan REM.")

    if not LINEARMODELS_AVAILABLE:
        st.error(
            "Package `linearmodels` belum terinstall. "
            "Jalankan perintah: pip install linearmodels"
        )
        st.stop()

    st.subheader("Spesifikasi Model")

    col_model1, col_model2 = st.columns(2)

    with col_model1:
        dependent_var = st.selectbox(
            "Variabel Dependen",
            options=["Kemiskinan"],
            index=0
        )

        independent_vars = st.multiselect(
            "Variabel Independen",
            options=[
                "DBH", "DAU", "DAK_Fisik",
                "DAK_Non_Fisik", "Dana_Desa", "DID", "Total_TKD"
            ],
            default=[
                "DBH", "DAU", "DAK_Fisik",
                "DAK_Non_Fisik", "Dana_Desa", "DID"
            ]
        )

    with col_model2:
        model_type = st.selectbox(
            "Jenis Model",
            options=[
                "CEM / Pooled OLS",
                "FEM - Entity Effect",
                "FEM - Time Effect",
                "FEM - Two Way Effect",
                "REM / Random Effects"
            ],
            index=0
        )

        cov_option = st.selectbox(
            "Jenis Standard Error",
            options=[
                "Unadjusted",
                "Robust",
                "Clustered by Kabupaten",
                "Clustered by Tahun",
                "Clustered by Kabupaten dan Tahun"
            ],
            index=1
        )

    if len(independent_vars) == 0:
        st.warning("Pilih minimal satu variabel independen.")
        st.stop()

    if "Total_TKD" in independent_vars:
        overlapping_vars = [var for var in tkd_cols if var in independent_vars]
        if overlapping_vars:
            st.warning(
                "Total_TKD adalah penjumlahan DBH, DAU, DAK_Fisik, DAK_Non_Fisik, "
                "Dana_Desa, dan DID. Jangan masukkan Total_TKD bersamaan dengan "
                "komponen penyusunnya karena akan menyebabkan multikolinearitas sempurna."
            )

    st.divider()

    # =========================
    # INFORMASI DATA MODEL
    # =========================
    model_cols = ["Kabupaten", "Tahun", dependent_var] + independent_vars
    df_model_check = df_filtered[model_cols].dropna().copy()

    n_obs_model = df_model_check.shape[0]
    n_entity_model = df_model_check["Kabupaten"].nunique()
    n_time_model = df_model_check["Tahun"].nunique()
    n_x_model = len(independent_vars)

    col_data1, col_data2, col_data3, col_data4 = st.columns(4)

    with col_data1:
        st.metric("Observasi Model", n_obs_model)

    with col_data2:
        st.metric("Jumlah Kabupaten", n_entity_model)

    with col_data3:
        st.metric("Jumlah Tahun", n_time_model)

    with col_data4:
        st.metric("Jumlah Variabel X", n_x_model)

    if n_obs_model < 20:
        st.warning(
            "Jumlah observasi model relatif kecil. Hasil estimasi perlu dibaca hati-hati."
        )

    if n_x_model >= n_obs_model / 3:
        st.warning(
            "Jumlah variabel independen relatif banyak dibanding observasi. "
            "Model berisiko tidak stabil."
        )

    st.divider()

    # =========================
    # JALANKAN MODEL
    # =========================
    run_model = st.button("Jalankan Estimasi Model", type="primary")

    if run_model:

        try:
            result, df_model_used = estimate_panel_model(
                df_input=df_filtered,
                dependent_var=dependent_var,
                independent_vars=independent_vars,
                model_type=model_type,
                cov_option=cov_option
            )

            effect_count = get_effect_count(df_model_used, model_type)
            estimated_params = len(result.params) + effect_count

            if result.nobs <= estimated_params + 3:
                st.warning(
                    "Derajat kebebasan model sangat sempit. "
                    "Ini sering terjadi jika observasi kecil tetapi model memakai banyak variabel "
                    "atau efek tetap. Interpretasi statistik harus sangat hati-hati."
                )

            st.success("Estimasi model berhasil dijalankan.")

            # =========================
            # RINGKASAN MODEL
            # =========================
            st.subheader("Ringkasan Model")

            metrics = get_model_metrics(result)

            met1, met2, met3, met4, met5 = st.columns(5)

            with met1:
                st.metric("Observasi", f"{metrics['Observasi']}")

            with met2:
                st.metric("R-squared", f"{metrics['R-squared']:.4f}")

            with met3:
                st.metric("R-squared Within", f"{metrics['R-squared Within']:.4f}")

            with met4:
                st.metric("R-squared Overall", f"{metrics['R-squared Overall']:.4f}")

            with met5:
                st.metric("Root MSE", f"{metrics['Root MSE']:.4f}")

            st.write("**Model yang digunakan:**", model_type)
            st.write("**Standard error:**", cov_option)
            st.write("**Variabel dependen:**", dependent_var)
            st.write("**Variabel independen:**", ", ".join(independent_vars))

            # =========================
            # PERSAMAAN MODEL
            # =========================
            st.subheader("Persamaan Model Terestimasi")

            equation = build_equation(result, dependent_var, model_type)
            st.code(equation)

            st.info(
                "Persamaan di atas adalah bentuk estimasi berdasarkan koefisien model. "
                "Untuk FEM, komponen μᵢ menunjukkan efek khusus kabupaten, sedangkan λₜ menunjukkan efek khusus tahun."
            )

            # =========================
            # TABEL KOEFISIEN
            # =========================
            st.subheader("Tabel Koefisien")

            coef_table = make_coef_table(result)

            st.dataframe(
                coef_table,
                use_container_width=True,
                hide_index=True
            )

            # =========================
            # VARIABEL SIGNIFIKAN
            # =========================
            st.subheader("Ringkasan Signifikansi")

            significant_vars = coef_table[
                (coef_table["P-Value"] < 0.05)
                & (coef_table["Variabel"] != "const")
            ]["Variabel"].tolist()

            if len(significant_vars) > 0:
                st.success(
                    "Variabel yang signifikan pada tingkat 5%: "
                    + ", ".join(significant_vars)
                )
            else:
                st.warning(
                    "Tidak ada variabel independen yang signifikan pada tingkat 5%."
                )

            # =========================
            # INTERPRETASI OTOMATIS SEDERHANA
            # =========================
            st.subheader("Interpretasi Awal")

            for _, row in coef_table.iterrows():
                var = row["Variabel"]

                if var == "const":
                    continue

                coef = row["Koefisien"]
                pval = row["P-Value"]

                arah = "positif" if coef > 0 else "negatif"
                status = "signifikan" if pval < 0.05 else "tidak signifikan"

                st.write(
                    f"- **{var}** memiliki koefisien **{arah}** sebesar "
                    f"**{coef:.4f}** dan **{status}** pada tingkat 5% "
                    f"(p-value = {pval:.4f})."
                )

            st.warning(
                "Interpretasi ini masih bersifat statistik-asosiatif. "
                "Jangan langsung menyebut pengaruh kausal sebelum model terpilih, "
                "uji diagnostik, dan argumentasi teoritisnya kuat."
            )

            # =========================
            # FITTED VS ACTUAL
            # =========================
            st.subheader("Actual vs Fitted Value")

            df_plot = df_model_used.reset_index().copy()
            df_plot["Actual"] = result.model.dependent.dataframe.iloc[:, 0].values
            df_plot["Fitted"] = result.fitted_values.iloc[:, 0].values
            df_plot["Residual"] = result.resids.values

            fig_fit = px.scatter(
                df_plot,
                x="Actual",
                y="Fitted",
                color="Kabupaten",
                hover_data=["Kabupaten", "Tahun"],
                title="Actual vs Fitted Value"
            )
            st.plotly_chart(fig_fit, use_container_width=True)

            st.subheader("Residual per Tahun")

            fig_resid = px.line(
                df_plot,
                x="Tahun",
                y="Residual",
                color="Kabupaten",
                markers=True,
                title="Residual Model per Kabupaten dan Tahun"
            )
            st.plotly_chart(fig_resid, use_container_width=True)

            # =========================
            # RAW OUTPUT
            # =========================
            with st.expander("Lihat Output Lengkap Model"):
                st.code(str(result.summary))

        except Exception as e:
            st.error("Estimasi model gagal dijalankan.")
            st.exception(e)

            st.info(
                "Biasanya error terjadi karena multikolinearitas sempurna, "
                "variabel terlalu banyak dibanding observasi, atau model fixed effects "
                "menyerap variasi variabel tertentu."
            )