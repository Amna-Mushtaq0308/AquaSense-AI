from Module_C_Neural_Network.neural_network import main as neural_network_main
def main():
    while True:
        print("\n================================")
        print(" WATER POTABILITY PREDICTION")
        print("================================")
        print("1. Neural Network Module")
        print("2. Exit")
        choice = input("\nEnter your choice: ")
        if choice == "1":
            neural_network_main()

        elif choice == "2":
            print("Exiting Water Potability Prediction.")
            break

        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    main()
