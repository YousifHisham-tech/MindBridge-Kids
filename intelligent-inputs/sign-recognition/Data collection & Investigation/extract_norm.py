import csv
import os

input_path = r'D:\College\Senior\Graduation project\MindBridge-Kids\intelligent-inputs\sign-recognition\Data collection & Investigation\Data Product\video_keypoint_coordinates.csv'
output_path = r'D:\College\Senior\Graduation project\MindBridge-Kids\intelligent-inputs\sign-recognition\Data collection & Investigation\Data Product\normalized_coordinates.csv'

with open(input_path, newline='', encoding='utf-8') as infile:
    reader = csv.DictReader(infile)
    # Find columns ending with _norm
    norm_fields = [field for field in reader.fieldnames if field.endswith('_norm')]
    writer = csv.DictWriter(open(output_path, 'w', newline='', encoding='utf-8'), fieldnames=norm_fields)
    writer.writeheader()
    for row in reader:
        writer.writerow({field: row[field] for field in norm_fields})
print('Done', len(norm_fields), 'columns written to', output_path)
