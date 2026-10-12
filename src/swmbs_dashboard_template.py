from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="SWMBS Operations Dashboard", layout="wide")
    st.title("🛠️ SWMBS Operations Dashboard")

    st.markdown(
        """
        This dashboard is tailored for municipal sanitation and solid waste operations teams.
        It emphasizes zone criticality, crew dispatch, and compliance-driven cleanup priorities.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Critical zones", "7")
    col2.metric("Crew assignments", "14")
    col3.metric("Response SLA", "3.4h")

    st.subheader("Hotspot map prioritization")
    heatmap = [
        {"Segment": "S-104", "Score": 18.6, "Grade": "Very Dirty", "Crew": "Zone A", "Status": "Dispatch ready"},
        {"Segment": "S-207", "Score": 13.4, "Grade": "Dirty", "Crew": "Zone B", "Status": "Assigned"},
        {"Segment": "S-312", "Score": 9.2, "Grade": "Moderate", "Crew": "Zone C", "Status": "Monitoring"},
    ]
    st.dataframe(heatmap, use_container_width=True)

    st.subheader("Operational task queue")
    tasks = [
        {"Zone": "Zone A", "Waste Type": "Wet waste", "Priority": "Critical", "ETA": "45 min"},
        {"Zone": "Zone B", "Waste Type": "Dry waste", "Priority": "High", "ETA": "1.5h"},
        {"Zone": "Zone C", "Waste Type": "E-waste", "Priority": "High", "ETA": "2h"},
    ]
    st.dataframe(tasks, use_container_width=True)

    st.subheader("Category criticality")
    criticality = {
        "Dry waste": 46,
        "Wet waste": 31,
        "E-waste": 23,
    }
    st.bar_chart(criticality)


if __name__ == "__main__":
    main()
