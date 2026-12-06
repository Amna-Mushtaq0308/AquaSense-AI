
from Knn_module import main as knn_main
from Module_C_Neural_Network.neural_network import main as neural_network_main


def main():

    while True:

        print("\n================================")
        print(" WATER POTABILITY PREDICTION")
        print("================================")
        print("1. KNN Module")
        print("2. Neural Network Module")
        print("3. Exit")

        choice = input("\nEnter your choice: ")

        if choice == "1":
            knn_main()

        elif choice == "2":
            neural_network_main()

        elif choice == "3":
            print("\nExiting Water Potability Prediction.")
            break

        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    main()
