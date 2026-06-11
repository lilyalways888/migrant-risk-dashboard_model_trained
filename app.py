
import pandas as pd
import streamlit as st
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Migrant Risk Dashboard",
    layout="wide"
)

# Load data and trained model
DATA_FILE = "missing_migrants_prepared.csv"
MODEL_FILE = "random_forest_high_risk_model.pkl"

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

df = load_data()
model_package = load_model()

rf_model = model_package["model"]
model_features = model_package["features"]

# Column names
region_col = "region"
route_col = "migration_route"
country_col = "country_of_incident"
unsd_col = "unsd_geographic_grouping"
cause_col = "cause_category"

risk_col = "total_dead_and_missing"
high_risk_col = "high_risk_incident"

lat_col = "latitude"
lon_col = "longitude"
year_col = "year"
month_col = "month"
source_quality_col = "source_quality"

# Basic data cleaning for dashboard display
df[risk_col] = pd.to_numeric(df[risk_col], errors="coerce").fillna(0)
df[high_risk_col] = pd.to_numeric(df[high_risk_col], errors="coerce").fillna(0)

df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
df[year_col] = pd.to_numeric(df[year_col], errors="coerce")
df[month_col] = pd.to_numeric(df[month_col], errors="coerce")
df[source_quality_col] = pd.to_numeric(df[source_quality_col], errors="coerce")

for col in [region_col, route_col, country_col, unsd_col, cause_col]:
    df[col] = df[col].fillna("Unknown").astype(str)


# App title
st.title("Migrant Incident Risk Assessment Dashboard")

st.write("""
This dashboard is a Streamlit-based deployment prototype.
It visualizes migrant incident patterns and uses a trained Random Forest model
to predict whether a selected incident situation is likely to be high-risk.
""")


# Sidebar
page = st.sidebar.radio(
    "Choose a page",
    ["Overview", "Risk Ranking", "Risk Map", "ML Risk Prediction", "Data Preview"]
)


# Page 1: Overview
if page == "Overview":
    st.header("1. Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Incidents", f"{len(df):,}")
    col2.metric("High-Risk Incidents", f"{int(df[high_risk_col].sum()):,}")
    col3.metric("High-Risk Rate", f"{df[high_risk_col].mean() * 100:.2f}%")
    col4.metric("Total Dead and Missing", f"{int(df[risk_col].sum()):,}")

    st.subheader("Incident Trend by Year")

    yearly = (
        df.dropna(subset=[year_col])
        .groupby(year_col)
        .agg(
            total_incidents=(year_col, "count"),
            high_risk_incidents=(high_risk_col, "sum"),
            total_dead_missing=(risk_col, "sum")
        )
        .reset_index()
    )

    fig_year = px.line(
        yearly,
        x=year_col,
        y="total_incidents",
        markers=True,
        title="Number of Incidents by Year"
    )

    st.plotly_chart(fig_year, use_container_width=True)

    st.write("""
    High-risk incidents are defined as incidents with five or more dead or missing persons.
    """)

# Page 2: Risk Ranking
elif page == "Risk Ranking":
    st.header("2. Region and Migration Route Risk Ranking")

    ranking_type = st.radio(
        "Select ranking type",
        ["Region", "Migration Route", "Cause Category"],
        horizontal=True
    )

    if ranking_type == "Region":
        group_col = region_col
        title_name = "Regions"
    elif ranking_type == "Migration Route":
        group_col = route_col
        title_name = "Migration Routes"
    else:
        group_col = cause_col
        title_name = "Cause Categories"

    ranking = (
        df.groupby(group_col)
        .agg(
            total_incidents=(group_col, "count"),
            high_risk_incidents=(high_risk_col, "sum"),
            total_dead_missing=(risk_col, "sum")
        )
        .reset_index()
    )

    ranking["high_risk_rate"] = ranking["high_risk_incidents"] / ranking["total_incidents"]
    ranking = ranking.sort_values("total_dead_missing", ascending=False).head(10)

    fig_rank = px.bar(
        ranking,
        x=group_col,
        y="total_dead_missing",
        hover_data=["total_incidents", "high_risk_incidents", "high_risk_rate"],
        title=f"Top 10 {title_name} by Total Dead and Missing"
    )

    st.plotly_chart(fig_rank, use_container_width=True)

    st.subheader("Ranking Table")
    st.dataframe(ranking, use_container_width=True)


# Page 3: Risk Map

elif page == "Risk Map":
    st.header("3. Incident Risk Map")

    map_df = df.dropna(subset=[lat_col, lon_col]).copy()

    map_df = map_df[
        (map_df[lat_col].between(-90, 90)) &
        (map_df[lon_col].between(-180, 180))
    ]

    selected_region = st.selectbox(
        "Filter by region",
        ["All"] + sorted(map_df[region_col].dropna().astype(str).unique())
    )

    if selected_region != "All":
        map_df = map_df[map_df[region_col].astype(str) == selected_region]

    if len(map_df) == 0:
        st.warning("No location data available for this selection.")
    else:
        fig_map = px.scatter_geo(
            map_df,
            lat=lat_col,
            lon=lon_col,
            color=high_risk_col,
            size=risk_col,
            hover_name=country_col,
            hover_data={
                region_col: True,
                route_col: True,
                cause_col: True,
                year_col: True,
                risk_col: True,
                lat_col: False,
                lon_col: False
            },
            projection="natural earth",
            title="Geographical Distribution of Migrant Incidents"
        )

        fig_map.update_layout(height=650)
        st.plotly_chart(fig_map, use_container_width=True)


# Page 4: ML Risk Prediction

elif page == "ML Risk Prediction":
    st.header("4. ML-based High-Risk Incident Prediction")

    st.write("""
    This tool uses the trained Random Forest model to predict whether a migrant incident
    is likely to be high-risk. The model uses incident attributes such as region,
    migration route, country, cause category, location, time features, source quality,
    and demographic reporting indicators.
    """)

    def get_options(column_name):
        return sorted(df[column_name].dropna().astype(str).unique())

    col1, col2 = st.columns(2)

    with col1:
        selected_region = st.selectbox(
            "Select Region",
            get_options(region_col)
        )

        selected_route = st.selectbox(
            "Select Migration Route",
            get_options(route_col)
        )

        selected_country = st.selectbox(
            "Select Country of Incident",
            get_options(country_col)
        )

        selected_unsd = st.selectbox(
            "Select UNSD Geographic Grouping",
            get_options(unsd_col)
        )

        selected_cause = st.selectbox(
            "Select Cause Category",
            get_options(cause_col)
        )

    with col2:
        selected_year = st.selectbox(
            "Select Year",
            sorted(df[year_col].dropna().astype(int).unique())
        )

        selected_month = st.selectbox(
            "Select Month",
            list(range(1, 13))
        )

        selected_quarter = (selected_month - 1) // 3 + 1

        selected_weekend = st.selectbox(
            "Is Weekend?",
            ["No", "Yes"]
        )

        selected_source_quality = st.selectbox(
            "Select Source Quality",
            sorted(df[source_quality_col].dropna().astype(int).unique())
        )

        input_latitude = st.number_input(
            "Latitude",
            value=float(df[lat_col].median())
        )

        input_longitude = st.number_input(
            "Longitude",
            value=float(df[lon_col].median())
        )

    st.subheader("Demographic Reporting Information")

    col3, col4, col5 = st.columns(3)

    with col3:
        children_reported = st.selectbox(
            "Children Reported?",
            ["No", "Yes"]
        )

    with col4:
        female_reported = st.selectbox(
            "Female Reported?",
            ["No", "Yes"]
        )

    with col5:
        male_reported = st.selectbox(
            "Male Reported?",
            ["No", "Yes"]
        )

    if st.button("Predict High-Risk Incident"):

        input_data = pd.DataFrame([{
            "region": selected_region,
            "migration_route": selected_route,
            "country_of_incident": selected_country,
            "unsd_geographic_grouping": selected_unsd,
            "cause_category": selected_cause,
            "latitude": input_latitude,
            "longitude": input_longitude,
            "year": selected_year,
            "month": selected_month,
            "quarter": selected_quarter,
            "is_weekend": 1 if selected_weekend == "Yes" else 0,
            "source_quality": selected_source_quality,
            "route_known": 0 if selected_route == "Unknown" else 1,
            "has_children_reported": 1 if children_reported == "Yes" else 0,
            "has_female_reported": 1 if female_reported == "Yes" else 0,
            "has_male_reported": 1 if male_reported == "Yes" else 0
        }])

        # Keep the same feature order as the training dataset
        input_data = input_data[model_features]

        prediction = rf_model.predict(input_data)[0]
        probability = rf_model.predict_proba(input_data)[0][1]

        st.subheader("Prediction Result")

        st.metric(
            "Predicted High-Risk Probability",
            f"{probability * 100:.2f}%"
        )

        if prediction == 1:
            st.error("Prediction: High-Risk Incident")
            st.write("Suggested attention level: Priority monitoring")
        else:
            st.success("Prediction: Lower-Risk Incident")
            st.write("Suggested attention level: Regular monitoring")

        st.subheader("Input Data Used by the Model")
        st.dataframe(input_data, use_container_width=True)

# Page 5: Data Preview


elif page == "Data Preview":
    st.header("5. Data Preview")

    st.write("Prepared dataset preview:")
    st.dataframe(df.head(30), use_container_width=True)

    st.write("Dataset columns:")
    st.write(list(df.columns))

    st.write("Features used by the deployed model:")
    st.write(model_features)
