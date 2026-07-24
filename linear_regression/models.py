import numpy as np
import matplotlib.pyplot as plt
class LinearRegression:
    def __init__(self):
        # initialising weights: just weight and bias are those applicable to normalised inputs, recovered are for original inputs
        self.__weight = 1
        self.__bias = 0
        self.__recovered_weight = 0
        self.__recovered_bias = 0

    def mse(self, targets, predictions): #accepts numpy arrays in the shape of vectors
        differences = targets - predictions
        sq_differences = np.square(differences)
        sum_sq_differences = np.sum(sq_differences)
        mse = sum_sq_differences / targets.shape[0]
        return mse
    
    def fit(self, inputs, targets, learning_rate):
        print(f'fitting a model with learning rate {learning_rate}')
        # normalise inputs
        normalised_inputs = self.normalise(inputs)
        # initialise a loss history object
        self.history = []
        while True:
            # initial prediction
            predictions = self.predict_normalised(normalised_inputs)
            mse = self.mse(targets, predictions)
            # weights update
            differences = targets - predictions
            sum_differences = np.sum(differences)
            sum_inputs_diff = np.sum(normalised_inputs * differences)
            grad_w = (-2 / inputs.shape[0]) * sum_inputs_diff
            self.__weight -= grad_w * learning_rate
            grad_b = (-2 / inputs.shape[0]) * sum_differences
            self.__bias -= grad_b * learning_rate
            # stopping condition
            new_predictions = self.predict_normalised(normalised_inputs)
            new_mse = self.mse(targets, new_predictions)
            # append the current MSE loss to loss history
            self.history.append(new_mse)
            relative_loss_improvement = (mse - new_mse) / mse
            if  relative_loss_improvement < 0.001 and relative_loss_improvement > 0:
                break
        #updating the weights for original data 
        self.recover_weights(inputs)
        print(f'The model has been fitted. Number of iterations: {len(self.history)}')

    def predict_normalised(self, normalised_inputs):
        return self.__weight * normalised_inputs + self.__bias

    #only used with un-normalised data
    def predict(self, inputs):
        return self.__recovered_weight * inputs + self.__recovered_bias

    def return_weights(self):
        return (self.__recovered_weight, self.__recovered_bias)

    def normalise(self, inputs):
        mean = np.mean(inputs)
        std = np.std(inputs)
        normalised_inputs = (inputs - mean)/std
        return normalised_inputs

    def recover_weights(self, inputs):
        mean = np.mean(inputs)
        std = np.std(inputs)
        self.__recovered_weight = self.__weight / std
        self.__recovered_bias = self.__bias - ((self.__weight * mean) / std)

    def plot_history(self):
        plt.plot(range(len(self.history)), self.history)
