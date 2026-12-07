"""Run FBCCA + TRCA voting with an explicit car serial port and optional CH4 guard."""
from car.run_trca_vote_preview import main as run_vote


def main(argv=None):
    run_vote(argv, car=True)


if __name__ == '__main__':
    main()
