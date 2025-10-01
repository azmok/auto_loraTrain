from PIL import Image, ImageDraw

# Sample XY data
x_values = [0, 1, 2, 3, 4, 5]
y_values = [0, 1, 4, 9, 16, 25]

# Image canvas
width, height = 400, 300
img = Image.new("RGB", (width, height), "white")
draw = ImageDraw.Draw(img)

# Convert data to canvas coordinates
def to_canvas_coords(x, y):
    # simple linear mapping
    cx = int(x / max(x_values) * (width - 50)) + 25
    cy = height - int(y / max(y_values) * (height - 50)) - 25
    return cx, cy

# Draw axes
draw.line((25, 0, 25, height-25), fill="black", width=2)  # Y axis
draw.line((25, height-25, width, height-25), fill="black", width=2)  # X axis

# Draw data points and lines
points = [to_canvas_coords(x, y) for x, y in zip(x_values, y_values)]
draw.line(points, fill="blue", width=2)
for p in points:
    draw.ellipse((p[0]-3, p[1]-3, p[0]+3, p[1]+3), fill="red")

# Save or show
img.show()
img.save("xy_plot.png")
