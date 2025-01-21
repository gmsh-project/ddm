import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

# Get all CSV files matching the pattern
csv_files = glob.glob("l2*.csv")

# Check if any files were found
if not csv_files:
    print("No files found matching the pattern 'l2*.csv'")
    exit()

# Plot first entries
plt.figure(figsize=(10, 6))
for file in csv_files:
    # Extract the filename without the extension
    filename = os.path.splitext(os.path.basename(file))[0]
    
    # Read the CSV file into a DataFrame
    df = pd.read_csv(file, header=None, delimiter=';')
    
    # Plot the first entries (column 0)
    if "oras" in filename:
        plt.semilogy(df.index, df[0], label=f"{filename} (first entry)", linestyle='--')
    else:
        plt.semilogy(df.index, df[0], label=f"{filename} (first entry)")

# Add plot details for first entries
plt.xlabel('Iteration')
plt.ylabel('Rel L² error')
plt.title('L² error over iterations of GMRES(50)')
plt.legend()
plt.grid(True)
plt.savefig("l2_error_over_iterations.png")
plt.show()

# Plot second entries
plt.figure(figsize=(10, 6))
for file in csv_files:
    # Extract the filename without the extension
    filename = os.path.splitext(os.path.basename(file))[0]
    
    # Read the CSV file into a DataFrame
    df = pd.read_csv(file, header=None, delimiter=';')
    
    # Plot the second entries (column 1)
    if 1 in df.columns:  # Check if the second column exists
        if "oras" in filename:
            plt.semilogy(df.index, df[1]/df[1][0], label=f"{filename}", linestyle='--')
        else:
            plt.semilogy(df.index, df[1]/df[1][0], label=f"{filename}")
    else:
        print(f"File {filename} does not have a second column.")

# Add plot details for second entries
plt.xlabel('Iteration')
plt.ylabel('Relative residual')
plt.title('Residual over iterations of GMRES(50)')
plt.legend()
plt.grid(True)
plt.savefig("residual_over_iterations.png")
plt.show()

# Plot first entry as a function of the second entry
plt.figure(figsize=(10, 6))
for file in csv_files:
    # Extract the filename without the extension
    filename = os.path.splitext(os.path.basename(file))[0]
    
    # Read the CSV file into a DataFrame
    df = pd.read_csv(file, header=None, delimiter=';')
    
    # Check if both columns exist
    if 1 in df.columns:
        plt.loglog(df[1]/df[1][0], df[0], label=f"{filename}", linestyle="solid" if "oras" not in filename else "dashed")
    else:
        print(f"File {filename} does not have both columns for plotting first vs second.")

# Add plot details for the first entry as a function of the second
plt.xlabel('Relative residual')
plt.ylabel('Relative error')
plt.title('L² error as a function of the residual')
plt.gca().invert_xaxis()  # Flip the x-axis
plt.legend()
plt.grid(True)
plt.savefig("l2_vs_residual.png")
plt.show()
