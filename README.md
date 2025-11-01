# NYPD Shooting Incidents: DBSCAN Cluster Analysis

## 📄 Project Description
This project analyzes the NYPD Shooting Incident dataset to identify high-density "hotspots" of shooting incidents in New York City. It uses the **DBSCAN** clustering algorithm to group geographically close incidents and visualizes the results on an interactive Folium map.

The analysis is contained in the `NYPD_Cluster_Analysis.ipynb` notebook.

---

## 🚀 Technologies Used
* **Python**
* **Jupyter Notebook**
* **Pandas:** For data loading and cleaning.
* **Scikit-learn (Sklearn):** For data scaling (StandardScaler), K-distance calculation (NearestNeighbors), and DBSCAN clustering.
* **Matplotlib / Seaborn:** For static visualization of clusters.
* **Folium:** For generating the interactive HTML map.

---

## 🛠️ How to Run
1.  Clone this repository.
2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    3.  **Download the data:**
    * You must download the `NYPD_Shooting_Incident_Data__Historic_.csv` file from the [NYC Open Data Portal](https://data.cityofnewyork.us/Public-Safety/NYPD-Shooting-Incident-Data-Historic-/833y-fsy8) and place it in the project's root folder.
4.  Launch Jupyter Lab/Notebook and open `NYPD_Cluster_Analysis.ipynb`.
5.  Run all cells.

---

## 📈 Results
The script will:
1.  Generate a K-distance plot to justify the `eps` parameter.
2.  Display a static `scatterplot` of the identified clusters.
3.  Save an interactive map as `nypd_clusters_map.html`.