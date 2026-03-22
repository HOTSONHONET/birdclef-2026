import pandas as pd
import folium
from tqdm import tqdm
from ast import literal_eval
from folium.plugins import MarkerCluster
from pathlib import Path
import random


def get_random_color():
    return "#{:06x}".format(random.randint(0, 0xFFFFFF))


if __name__ == "__main__":
    tax_df = pd.read_csv("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/taxonomy.csv")

    unique_classes = tax_df["primary_label"].values.tolist()
    class_colors = {cls: get_random_color() for cls in unique_classes}

    train_df = pd.read_csv("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train.csv").sample(10000).reset_index(drop = True)
    # Center map
    center_lat = train_df["latitude"].mean()
    center_lon = train_df["longitude"].mean()

    MAP = folium.Map(location=[center_lat, center_lon], zoom_start=4)
    marker_cluster = MarkerCluster().add_to(MAP)

    for idx, row in tqdm(train_df.iterrows(), ncols=100, total = len(train_df)):
        primary_label = row['primary_label']

        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            popup=primary_label,
            color=class_colors[primary_label],
            fill=True,
            fill_color=class_colors[primary_label],
            fill_opacity=0.7,
            radius=4,
        ).add_to(marker_cluster)

        # for class_name in literal_eval(row['secondary_labels']):
        #     folium.Marker(
        #         location=[row["latitude"], row["longitude"]],
        #         popup=class_name,
        #         color=class_colors[class_name],
        #         fill=True,
        #         fill_color=class_colors[class_name],
        #         fill_opacity=0.7,
        #     ).add_to(marker_cluster)

    legend_items = ""

    for cls, color in class_colors.items():
        legend_items += f"""
        <div style="display:flex; align-items:center; margin-bottom:6px;">
            <span style="
                display:inline-block;
                width:14px;
                height:14px;
                background:{color};
                margin-right:8px;
                border:1px solid #333;
            "></span>
            <span>{cls}</span>
        </div>
        """

    legend_html = f"""
    <div style="
        position: fixed;
        bottom: 40px;
        left: 40px;
        width: 220px;
        max-height: 300px;
        overflow-y: auto;
        background-color: white;
        border: 2px solid grey;
        z-index: 9999;
        font-size: 14px;
        padding: 10px;
        box-shadow: 2px 2px 6px rgba(0,0,0,0.3);
    ">
        <div style="font-weight: bold; margin-bottom: 10px;">Classes</div>
        {legend_items}
    </div>
    """

    MAP.get_root().html.add_child(folium.Element(legend_html))

    save_dir = Path("analysis")
    save_dir.mkdir(exist_ok = True)
    MAP.save(save_dir / "birdclef_map.html")