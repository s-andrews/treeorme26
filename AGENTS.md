# TreeOrMe

This repository is created with the aim of building a machine learning model for image recognition, and then using this in a front end to test new images captured from users.

The system is called TreeOrMe and is designed to differentiate images of Christmas Trees from images of people.

## System Components

There are two main parts to the system.

## 1. Machine Learning Model

In the TrainingData folder are two subfolders "trees" and "headshots".  Each of these contains a collection of images of either trees (in trees) or people (in headshots) in various sizes and file formats.

The first part of the task is to use a python machine learning framework to build a model which can take in an image and will predict if it is an image of a tree or a person.  It should use only the images in the TrainingData folder to achieve this.  Every prediction should come with a percentage confidence value in the prediction.

The system should save the model in a format suitable for use in part two, and should also write the model generation code along with some validation metrics into a jupyter notebook for future review.

## 2. Web Front End to test new images

In the second part you should build a web front end using whatever components and frameworks you deem suitable.  This should have a front page which allows visitors to activate their webcam and take an image of them which will then be fed into the model and will show the results of the prediction and the percentage confidence.

# Technology

For the machine learning section you should use python ML frameworks and write the code into a jupyter notebook.  There is a python venv called "venv" in the root of the project folder which you can use.  You can use pip to install any required python packages to build the code.  You do not need to ask to either install packages or run python code to test or build the system.

For the front end there is no web framework installed, but node is present at C:\Program Files\nodejs\node.exe and npm is at C:\Program Files\nodejs\npm.  Chocolatey should also be installed if you need to compile node modules.  You can install whatever modules are needed for the front end.

Attempt to build the entire system without further prompting.  Document the decisions both in the jupyter notebook and also in the README.md file, which should contain install and usage instructions for the system.