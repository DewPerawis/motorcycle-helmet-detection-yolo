"""Convert Pascal VOC XML annotations to YOLO text labels."""

import os
import xml.etree.ElementTree as ET

# Names used in the XML files. Their order gives the YOLO class ids:
# 0 is shown as "helmet" and 1 as "head" in data.yaml.
CLASSES = ["With Helmet", "Without Helmet"]

XML_DIR = "dataset/annotations"
LABEL_DIR = "dataset/labels"


def voc_box_to_yolo(xmin, ymin, xmax, ymax, img_width, img_height):
    """Return (x_center, y_center, width, height), each divided by the image size."""
    x_center = ((xmin + xmax) / 2) / img_width
    y_center = ((ymin + ymax) / 2) / img_height
    width = (xmax - xmin) / img_width
    height = (ymax - ymin) / img_height
    return x_center, y_center, width, height


def convert_annotation(xml_path):
    """Return the YOLO label lines for one XML file. Unknown classes are skipped."""
    root = ET.parse(xml_path).getroot()
    img_width = int(root.find("size/width").text)
    img_height = int(root.find("size/height").text)

    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in CLASSES:
            continue
        bbox = obj.find("bndbox")
        corners = [int(bbox.find(tag).text) for tag in ("xmin", "ymin", "xmax", "ymax")]
        box = voc_box_to_yolo(*corners, img_width, img_height)
        lines.append(" ".join(str(value) for value in (CLASSES.index(name), *box)))
    return lines


def main():
    os.makedirs(LABEL_DIR, exist_ok=True)
    for xml_file in os.listdir(XML_DIR):
        if not xml_file.endswith(".xml"):
            continue
        lines = convert_annotation(os.path.join(XML_DIR, xml_file))
        label_path = os.path.join(LABEL_DIR, xml_file.replace(".xml", ".txt"))
        with open(label_path, "w") as f:
            f.writelines(line + "\n" for line in lines)
    print("XML converted to YOLO format successfully.")


if __name__ == "__main__":
    main()
