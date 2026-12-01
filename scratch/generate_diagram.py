"""
Generate clean PACS-styled inference workflow diagram
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

os.makedirs("assets", exist_ok=True)

fig, ax = plt.subplots(figsize=(14, 8), facecolor='#000000')
ax.set_facecolor('#000000')

# Workflow nodes: (x, y, w, h, title, subtitle)
nodes = [
    (0.5, 7.0, 3.2, 0.8, "1. USER RADIOGRAPH UPLOAD", "Frontal Chest X-Ray (PNG / JPG / JPEG)"),
    (4.5, 7.0, 3.2, 0.8, "2. INGESTION & FORMATTING", "OpenCV Decoder • 3-Channel RGB"),
    (8.5, 7.0, 3.2, 0.8, "3. MATRIX RESIZING", "Standardize to 224 × 224 Resolution"),
    (8.5, 5.2, 3.2, 0.8, "4. CLAHE CONTRAST ENHANCEMENT", "Clip Limit: 2.0 • Tile Grid: 8 × 8"),
    (4.5, 5.2, 3.2, 0.8, "5. PIXEL NORMALIZATION", "Pixel / 255.0 • Tensor: (1, 224, 224, 3)"),
    (0.5, 5.2, 3.2, 0.8, "6. PACS DISPLAY VIEWPORT", "Side-by-Side: Raw vs. CLAHE Enhanced"),
    
    (0.5, 3.2, 3.2, 1.0, "7A. SINGLE PATHOLOGY MODE", "Select 1 Target Model\n(e.g., Pneumonia vs. No Finding)"),
    (4.5, 3.2, 3.2, 1.0, "7B. 14-PATHOLOGY PANEL SCREENING", "Simultaneous Evaluation Across\nAll 14 Independent Classifiers"),
    (8.5, 3.2, 3.2, 1.0, "8. U-NET FORWARD PASS", "Encoder → Bottleneck → Decoder\nGAP → Dropout (0.3) → Sigmoid"),
    
    (8.5, 1.0, 3.2, 0.9, "9. RAW PROBABILITY", "Continuous Scalar P(Disease) ∈ [0, 1]"),
    (4.5, 1.0, 3.2, 0.9, "10. DISEASE THRESHOLD CHECK", "Compare vs. Calibrated θ_disease\n(e.g., Atelectasis: 0.67, Cardio: 0.55)"),
    (0.5, 1.0, 3.2, 0.9, "11. CLINICAL DIAGNOSTIC VERDICT", "POSITIVE (Disease Detected) if P ≥ θ\nNEGATIVE (No Finding) if P < θ")
]

# Draw nodes
for (x, y, w, h, title, sub) in nodes:
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="square,pad=0",
        linewidth=1.5,
        edgecolor="#444444",
        facecolor="#121212"
    )
    ax.add_patch(rect)
    
    ax.text(x + w/2, y + h*0.65, title, color="#FFFFFF", fontsize=9.5, fontweight="bold", ha="center", va="center")
    ax.text(x + w/2, y + h*0.30, sub, color="#AAAAAA", fontsize=8, ha="center", va="center")

# Arrow helper
def draw_arrow(p1, p2):
    ax.annotate(
        "", xy=p2, xytext=p1,
        arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", color="#FFFFFF", lw=1.5)
    )

# Connect top row
draw_arrow((3.7, 7.4), (4.5, 7.4))
draw_arrow((7.7, 7.4), (8.5, 7.4))

# Turn to middle row
draw_arrow((10.1, 7.0), (10.1, 6.0))
draw_arrow((8.5, 5.6), (7.7, 5.6))
draw_arrow((4.5, 5.6), (3.7, 5.6))

# Branch to bottom rows
draw_arrow((2.1, 5.2), (2.1, 4.2))
draw_arrow((2.1, 4.7), (6.1, 4.7))
draw_arrow((6.1, 4.7), (6.1, 4.2))

# From modes to U-Net
draw_arrow((3.7, 3.7), (4.5, 3.7))
draw_arrow((7.7, 3.7), (8.5, 3.7))

# To results
draw_arrow((10.1, 3.2), (10.1, 1.9))
draw_arrow((8.5, 1.45), (7.7, 1.45))
draw_arrow((4.5, 1.45), (3.7, 1.45))

ax.set_xlim(0, 12.2)
ax.set_ylim(0.4, 8.2)
ax.axis('off')

plt.title("OPERATIONAL RUNTIME FLOWCHART: IMAGE UPLOAD → CLAHE → U-NET → THRESHOLD → DIAGNOSIS", 
          color="#FFFFFF", fontsize=13, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig("assets/inference_workflow.png", dpi=200, facecolor=fig.get_facecolor(), edgecolor='none')
print("Successfully generated assets/inference_workflow.png")
