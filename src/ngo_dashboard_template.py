from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="NGO Waste Dashboard", layout="wide")
    st.title("🧹 NGO Cleanup Dashboard")

    st.markdown(
        """
        This dashboard is designed for NGOs and community cleanup coordinators.
        It focuses on waste type visibility, volunteer task prioritization, and
        hotspot tracking for community-led cleanup operations.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Hotspots", "12")
    col2.metric("Active volunteers", "48")
    col3.metric("Tasks closed", "89")

    st.subheader("Priority cleanup zones")
    sample = [
        {"Zone": "MG Road", "Dry": 42, "Wet": 15, "E-Waste": 3, "Priority": "High"},
        {"Zone": "Koramangala", "Dry": 31, "Wet": 22, "E-Waste": 5, "Priority": "Medium"},
        {"Zone": "Indiranagar", "Dry": 17, "Wet": 11, "E-Waste": 1, "Priority": "Low"},
    ]
    st.dataframe(sample, use_container_width=True)

    st.subheader("Volunteer task board")
    tasks = [
        {"Task": "Clean drainage edge", "Type": "Wet waste", "Volunteers": 4, "Status": "Open"},
        {"Task": "Collect e-waste bags", "Type": "E-waste", "Volunteers": 2, "Status": "In progress"},
        {"Task": "Dry waste sweep", "Type": "Dry waste", "Volunteers": 6, "Status": "Scheduled"},
    ]
    st.dataframe(tasks, use_container_width=True)

    st.subheader("Waste mix distribution")
    waste_chart = {
        "Dry waste": 58,
        "Wet waste": 27,
        "E-waste": 15,
    }
    st.bar_chart(waste_chart)


if __name__ == "__main__":
    main()
