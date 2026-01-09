#!/usr/bin/env python3
"""
Script to convert CSV column values from (mm/mm) to (mm)/15.59
"""
import pandas as pd
import sys

def convert_column(input_file, column_name):
    """
    Convert a column in CSV by dividing values by 15.59
    
    Args:
        input_file: Path to CSV file (will be modified in place)
        column_name: Name of the column to convert
    """
    # Read CSV file
    df = pd.read_csv(input_file)
    
    # Check if column exists
    if column_name not in df.columns:
        print(f"Error: Column '{column_name}' not found in CSV file")
        print(f"Available columns: {', '.join(df.columns)}")
        sys.exit(1)
    
    # Convert column values
    df["(mm/mm)"] = df[column_name] / 15.59
    
    # Save back to same file
    df.to_csv(input_file, index=False)
    print(f"Successfully converted column (mm/mm) in '{input_file}'")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python convert_column.py <csv_file> <column_name>")
        print("Example: python convert_column.py data.csv 'Strain (mm/mm)'")
        sys.exit(1)
    
    input_file = sys.argv[1]
    column_name = sys.argv[2]
    
    convert_column(input_file, column_name)
