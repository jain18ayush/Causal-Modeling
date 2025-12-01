#!/usr/bin/env python3
"""
Plot weight matrices of any size.
Visualizes individual weight matrices or tracks convergence over sample sizes.
"""

import numpy as np
import matplotlib.pyplot as plt
import glob
import argparse
import os
from pathlib import Path
from scm.WideSCM import WideSCM


def plot_single_matrix(matrix, title="Weight Matrix", save_path=None, show_plot=True):
    """
    Plot a single weight matrix as a heatmap.
    
    Args:
        matrix: numpy array of any shape
        title: title for the plot
        save_path: path to save the figure (optional)
        show_plot: whether to display the plot
    """
    fig, ax = plt.subplots(figsize=(max(8, matrix.shape[1] * 0.8), 
                                     max(6, matrix.shape[0] * 0.8)))
    
    im = ax.imshow(matrix, cmap='RdBu_r', aspect='auto', 
                   interpolation='nearest', vmin=-np.abs(matrix).max(), 
                   vmax=np.abs(matrix).max())
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Weight Value', rotation=270, labelpad=20)
    
    # Set labels and title
    ax.set_xlabel('To Variable', fontsize=12)
    ax.set_ylabel('From Variable', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add grid
    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_yticks(np.arange(matrix.shape[0]))
    ax.grid(True, alpha=0.3)
    
    # Add text annotations for each cell
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            text = ax.text(j, i, f'{matrix[i, j]:.3f}',
                          ha="center", va="center", color="black",
                          fontsize=8 if matrix.size < 100 else 6)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_matrix_convergence(matrix_files, save_path=None, show_plot=True):
    """
    Plot convergence of all matrix elements over sample sizes.
    
    Args:
        matrix_files: list of matrix file paths
        save_path: path to save the figure (optional)
        show_plot: whether to display the plot
    """
    # Load all matrices
    matrices = [np.load(f) for f in matrix_files]
    x_axis = [int(f.split('_')[-1].split('.')[0]) for f in matrix_files]
    
    # Sort by sample size
    sorted_indices = np.argsort(x_axis)
    x_axis = np.array(x_axis)[sorted_indices]
    matrices = [matrices[i] for i in sorted_indices]
    
    # Get matrix dimensions
    n_rows, n_cols = matrices[0].shape
    
    # Create subplots for each matrix element
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 3*n_rows))
    
    # Handle case where matrix is 1D or single element
    if n_rows == 1 and n_cols == 1:
        axes = [[axes]]
    elif n_rows == 1:
        axes = [axes]
    elif n_cols == 1:
        axes = [[ax] for ax in axes]
    
    # Try to get ground-truth matrix (for WideSCM)
    gt_matrix = None
    try:
        if n_rows == 7 and n_cols == 7:
            gt_matrix = WideSCM().get_causal_matrix()
    except Exception:
        gt_matrix = None

    # Extract and plot values for each matrix position
    for i in range(n_rows):
        for j in range(n_cols):
            ax = axes[i][j]
            vals = [matrix[i, j] for matrix in matrices]
            
            ax.plot(x_axis, vals, 'o-', linewidth=2, markersize=4)
            ax.set_xscale('log')
            ax.set_xlabel('Sample Size (log scale)', fontsize=9)
            ax.set_ylabel('Weight Value', fontsize=9)
            ax.set_title(f'W[{i},{j}]', fontsize=10, fontweight='bold')
            ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.3)
            ax.axhline(y=0, color='gray', linestyle=':', alpha=0.5)

            # Add ground-truth reference if available
            if gt_matrix is not None:
                ax.axhline(y=gt_matrix[i, j], color='red', linestyle='--', alpha=0.8)
    
    plt.suptitle('Weight Matrix Convergence vs. Sample Size', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved convergence plot to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def plot_matrix_summary(matrix_files, save_path=None, show_plot=True):
    """
    Plot summary statistics of matrices over sample sizes.
    
    Args:
        matrix_files: list of matrix file paths
        save_path: path to save the figure (optional)
        show_plot: whether to display the plot
    """
    # Load all matrices
    matrices = [np.load(f) for f in matrix_files]
    x_axis = [int(f.split('_')[-1].split('.')[0]) for f in matrix_files]
    
    # Sort by sample size
    sorted_indices = np.argsort(x_axis)
    x_axis = np.array(x_axis)[sorted_indices]
    matrices = [matrices[i] for i in sorted_indices]
    
    # Calculate statistics
    max_vals = [np.max(np.abs(matrix)) for matrix in matrices]
    mean_vals = [np.mean(np.abs(matrix)) for matrix in matrices]
    off_diag_vals = [np.mean(np.abs(matrix - np.diag(np.diag(matrix)))) 
                     for matrix in matrices]
    diag_vals = [np.mean(np.abs(np.diag(matrix))) for matrix in matrices]
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(x_axis, max_vals, 'o-', linewidth=2, markersize=6, 
            label='Max |Weight|', color='red')
    ax.plot(x_axis, mean_vals, 's-', linewidth=2, markersize=6, 
            label='Mean |Weight|', color='blue')
    ax.plot(x_axis, off_diag_vals, '^-', linewidth=2, markersize=6, 
            label='Mean |Off-diagonal|', color='green')
    ax.plot(x_axis, diag_vals, 'v-', linewidth=2, markersize=6, 
            label='Mean |Diagonal|', color='orange')
    
    ax.set_xscale('log')
    ax.set_xlabel('Sample Size (log scale)', fontsize=12)
    ax.set_ylabel('Weight Value', fontsize=12)
    ax.set_title('Weight Matrix Statistics vs. Sample Size', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, which="both", ls="--", lw=0.5, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved summary plot to {save_path}")
    
    if show_plot:
        plt.show()
    else:
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Plot weight matrices of any size',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Plot a single matrix
  python plot_weight_matrix.py data/matrices/WideSCM/learned_weight_matrix_1000.npy
  
  # Plot convergence of all matrices in a directory
  python plot_weight_matrix.py data/matrices/WideSCM/ --convergence
  
  # Plot summary statistics
  python plot_weight_matrix.py data/matrices/WideSCM/ --summary
  
  # Plot single matrix and save
  python plot_weight_matrix.py matrix.npy --save output.png
        """
    )
    
    parser.add_argument('input', type=str,
                       help='Path to matrix file or directory containing matrices')
    parser.add_argument('--convergence', action='store_true',
                       help='Plot convergence of all matrix elements over sample sizes')
    parser.add_argument('--summary', action='store_true',
                       help='Plot summary statistics of matrices')
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save the plot (optional)')
    parser.add_argument('--no-show', action='store_true',
                       help='Do not display the plot (useful when saving)')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    if input_path.is_file():
        # Single matrix file
        matrix = np.load(input_path)
        title = f"Weight Matrix: {input_path.name}"
        plot_single_matrix(matrix, title=title, 
                          save_path=args.save, 
                          show_plot=not args.no_show)
        
    elif input_path.is_dir():
        # Directory of matrices
        matrix_files = sorted(glob.glob(str(input_path / '*.npy')),
                             key=lambda x: int(Path(x).stem.split('_')[-1]))
        
        if not matrix_files:
            print(f"No .npy files found in {input_path}")
            return
        
        print(f"Found {len(matrix_files)} matrix files")
        
        if args.convergence:
            save_path = args.save or 'weight_convergence.png'
            plot_matrix_convergence(matrix_files, save_path=save_path,
                                   show_plot=not args.no_show)
        elif args.summary:
            save_path = args.save or 'weight_summary.png'
            plot_matrix_summary(matrix_files, save_path=save_path,
                               show_plot=not args.no_show)
        else:
            # Plot the first matrix as example
            matrix = np.load(matrix_files[0])
            title = f"Example Weight Matrix: {Path(matrix_files[0]).name}"
            print(f"Displaying first matrix. Use --convergence or --summary for multiple matrices.")
            plot_single_matrix(matrix, title=title,
                             save_path=args.save,
                             show_plot=not args.no_show)
    else:
        print(f"Error: {input_path} is not a valid file or directory")
        return


if __name__ == '__main__':
    main()

