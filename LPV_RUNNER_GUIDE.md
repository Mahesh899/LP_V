# SPPU LP-V (Laboratory Practice V) Comprehensive Practical Runner Guide

Welcome to the ultimate practical running companion for **Laboratory Practice V (LP-V)**! This guide contains exact, copy-pasteable commands and expert debugging steps to compile, run, and verify every single high-performance computing (HPC) and deep learning (DL) practical in your repository.

---

## 🚀 Recommended Execution Mode: Google Colab (Zero-Setup)

Because HPC practicals contain CUDA (`.cu`) files and OpenMP codes, they require custom hardware (NVIDIA GPU) and specific compiler configurations that can be tricky to set up locally on Windows (e.g. MinGW lacking `lpthread` or `nvcc` missing Microsoft Visual Studio C++ Compiler `cl.exe` in the PATH).

To bypass all environment issues instantly, we have created a consolidated **`LPV_Colab_Master.ipynb`** in your workspace root.
1. Open [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload the `LPV_Colab_Master.ipynb` file.
3. In Colab, go to **Runtime > Change runtime type** and select **T4 GPU** (or any available GPU).
4. Click **Run All** or execute each cell step-by-step. The notebook programmatically writes your local source code, compiles it, and runs it instantly with full OpenMP & CUDA hardware support!

---

## 💻 Alternative Execution Mode: Local Windows Setup

If you prefer to run the practicals directly on your local Windows PC, follow the instructions below for each subject.

### Part 1: High Performance Computing (HPC)

HPC assignments use **OpenMP** (Open Multi-Processing) and **NVIDIA CUDA**.

#### 📁 Practical 1: Parallel Breadth First Search (BFS) & Depth First Search (DFS)
- **Source File**: `HPC/1_BFS_DFS.cpp`
- **What it does**: Implements parallel traversal of graphs using OpenMP constructs.
- **How to Compile & Run**:
  If your GCC compiler supports OpenMP, open your terminal (PowerShell) and run:
  ```powershell
  # Compile
  g++ -fopenmp HPC/1_BFS_DFS.cpp -o HPC/1_BFS_DFS.exe
  # Run
  .\HPC\1_BFS_DFS.exe
  ```
  *Note: If you get `cannot find -lpthread`, see the "Troubleshooting" section below.*

---

#### 📁 Practical 2: Parallel Bubble Sort & Parallel Merge Sort
- **Source File**: `HPC/2_parallel_bubble_merge.cpp`
- **What it does**: Compares the execution time of sequential vs. parallel sorting algorithms (Odd-Even Transposition sort for Bubble Sort and Sectional tasking for Merge Sort).
- **How to Compile & Run**:
  ```powershell
  # Compile
  g++ -fopenmp HPC/2_parallel_bubble_merge.cpp -o HPC/2_parallel_bubble.exe
  # Run
  .\HPC\2_parallel_bubble.exe
  ```

---

#### 📁 Practical 3: Parallel Reduction (Min, Max, Sum, Average)
- **C++ Version**: `HPC/3_parallel_reduction.cpp` (OpenMP)
- **CUDA Version**: `HPC/3_parallel_reduction.cu` (NVIDIA CUDA)
- **What it does**: Performs reduction operations in parallel using stride-based binary trees.
- **How to Run C++ OpenMP**:
  ```powershell
  g++ -fopenmp HPC/3_parallel_reduction.cpp -o HPC/3_reduction.exe
  .\HPC\3_reduction.exe
  ```
- **How to Run CUDA (Requires NVIDIA GPU & cl.exe in PATH)**:
  Before running, remove the first line `%%cu` (which is a Colab-only tag) or compile:
  ```powershell
  # Compile (removes %%cu on the fly using PowerShell and compiles)
  Get-Content HPC\3_parallel_reduction.cu | Select-Object -Skip 1 | Out-File -Encoding ascii temp.cu
  nvcc temp.cu -o HPC\3_reduction_cuda.exe
  # Run
  .\HPC\3_reduction_cuda.exe
  # Clean up temp
  Remove-Item temp.cu
  ```

---

#### 📁 Practical 4: Vector Addition & Matrix Multiplication (CUDA)
- **Vector Addition**: `HPC/4_vector_addition.cu`
- **Matrix Multiplication**: `HPC/4_matrix_multiplication.cu`
- **How to Compile & Run (using the PowerShell script to strip Colab `%%cu` tags)**:
  - **Vector Addition**:
    ```powershell
    Get-Content HPC\4_vector_addition.cu | Select-Object -Skip 1 | Out-File -Encoding ascii temp_vec.cu
    nvcc temp_vec.cu -o HPC\vector_add.exe
    .\HPC\vector_add.exe
    Remove-Item temp_vec.cu
    ```
  - **Matrix Multiplication**:
    ```powershell
    Get-Content HPC\4_matrix_multiplication.cu | Select-Object -Skip 1 | Out-File -Encoding ascii temp_mat.cu
    nvcc temp_mat.cu -o HPC\matrix_mult.exe
    .\HPC\matrix_mult.exe
    Remove-Item temp_mat.cu
    ```

---

### Part 2: Deep Learning (DL)

DL assignments are written in Jupyter Notebooks (`.ipynb`) and utilize **Keras / TensorFlow**. Since you have Python 3.13 and TensorFlow fully installed and validated, you can run them directly in VS Code or Jupyter Notebook.

#### 📁 Practical 1: Boston House Price Prediction (Regression)
- **File**: `DL/1_Boston_House_Price_Prediction.ipynb`
- **Data File**: `DL/1_boston_housing.csv`
- **What it does**: Predicts real estate median prices based on features like crime rate, room count, and tax rate using a fully connected deep neural network.

#### 📁 Practical 2: Binary / Multiclass Classification
- **Files**: 
  - `DL/2_IMDB.ipynb` (Sentiment Analysis on reviews - Binary classification)
  - `DL/2_letter_recognition.ipynb` (Classification on Letter Recognition dataset - Multiclass)
- **What it does**: Classifies text sentiment (positive vs. negative) or identifies alphabetical letters from digital image descriptors.

#### 📁 Practical 3: Image Classification (Fashion MNIST)
- **File**: `DL/3_Fashion_MNIST.ipynb`
- **What it does**: Uses a Convolutional Neural Network (CNN) to classify clothing items into 10 categories (T-shirt, Trouser, Pullover, Dress, etc.).

#### 📁 Mini-project: Colorizer (Black & White to Color)
- **Folder**: `DL/Miniproject Colourizer`
- **File**: `colorize.py`
- **What it does**: Takes a grayscale photo and uses a custom neural network to output a vibrant, full-color image.
- **How to Run**:
  Navigate to the directory and run:
  ```powershell
  cd "DL\Miniproject Colourizer"
  pip install -r requirements.txt
  python colorize.py
  ```

---

## 🛠️ Common Windows Error Solutions (Troubleshooting)

### ❌ Error: `cannot find -lpthread` when compiling OpenMP on MinGW
- **Why it happens**: Older or basic MinGW (32-bit `mingw32`) setups only use standard Windows threads (`win32` thread model) and do not ship with the POSIX thread library (`pthread`) needed by OpenMP.
- **How to fix**:
  1. Download and install **MinGW-w64** (which supports `posix` thread models) from [WinLibs](https://winlibs.com/) or via MSYS2.
  2. Alternatively, use our **Google Colab Master Notebook** where GCC runs natively on Linux with full, pre-installed OpenMP support out of the box!

### ❌ Error: `nvcc fatal : Cannot find compiler 'cl.exe' in PATH`
- **Why it happens**: The CUDA Compiler (`nvcc`) is a pre-processor; it translates CUDA C++ code into normal C++ code and relies on Microsoft's Visual C++ Compiler (`cl.exe`) to finish compilation. If Visual Studio Build Tools aren't in your command-line path, NVCC cannot compile.
- **How to fix**:
  1. Search for **Developer PowerShell for VS** (or **Developer Command Prompt for VS**) in your Windows Start Menu.
  2. Open it, navigate to your repository folder, and run your compilation commands. Visual Studio automatically configures the environment and places `cl.exe` in the PATH inside that terminal!
  3. Alternatively, compile and run your CUDA files in **Google Colab**, where the GPU and NVCC are fully configured for you natively!
