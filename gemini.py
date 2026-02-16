import google.generativeai as genai

# Initialize the client
genai.configure(api_key='AIzaSyCx3b3a3w1-eL_7hX2oSYFGUc-VkIIXWwo')

# Call the Gemini model to generate an image based on a prompt
response = genai.generate(prompt="A futuristic city skyline at sunset")

# Print or use the response
print(response)
