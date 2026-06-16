import matplotlib.pyplot as plt

def plot_training_results(history):
    plt.figure(figsize=(12, 5))


    plt.subplot(1, 2, 1)
    plt.plot(history["recon_loss"], label="Recon Loss (MSE)")
    plt.title("Recon Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Error")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history["d_loss"], label="D Loss (BCE)", color='orange')
    plt.axhline(y=0.693, color='r', linestyle='--', label='')
    plt.title("Discriminator stability")
    plt.xlabel("Epoch")
    plt.legend()

    plt.tight_layout()
    plt.savefig("Checkpoints/training_plot.png")
    plt.show()