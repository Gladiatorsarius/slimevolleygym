from setuptools import setup

setup(
    name='slimevolleygym',
    version='0.1.0',
    keywords='games, environment, agent, rl, ai, gym',
    url='https://github.com/Gladiatorsarius/slimevolleygym',
    description='Slime Volleyball Gym Environment',
    packages=['slimevolleygym'],
    install_requires=[
        'gym==0.25.2',
        'numpy<2',
        'opencv-python>=4.5.0',
    ]
)
