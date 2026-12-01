import csv

input_path = r'D:\College\Senior\Graduation project\MindBridge-Kids\intelligent-inputs\sign-recognition\Data collection & Investigation\your_input.csv'
output_path = r'D:\College\Senior\Graduation project\MindBridge-Kids\intelligent-inputs\sign-recognition\Data collection & Investigation\normalized_output.csv'

with open(input_path, 'r', newline='', encoding='utf-8') as input_file:
    reader = csv.DictReader(input_file)

    # Find columns ending with _norm
    norm_fields = [
        field for field in reader.fieldnames
        if field.endswith('_norm')
    ]

    with open(output_path, 'w', newline='', encoding='utf-8') as output_file:
        writer = csv.DictWriter(output_file, fieldnames=norm_fields)
        writer.writeheader()

        for row in reader:
            writer.writerow({
                field: row[field]
                for field in norm_fields
            })
