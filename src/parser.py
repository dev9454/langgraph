##################################
# Author: robert.buecs@aptiv.com #
##################################

"""Parser module for the Graph Surgery tool."""

import argparse
import shutil
import logging
import os
import time

from src.setup_logging import logger


class Parser:

    """Parser class declaration for the Graph Surgery tool."""

    def __init__(self, sysargs: list):

        r"""
            Class constructor
        Args:
            sysargs: reference to sys.argv[1:] system arguments list
        """

        # Parse arguments
        self.__args = self.__parse_arguments(sysargs)

        # Verify existence of different files described by positional arguments
        if not os.path.exists(self.__args.model):
            logger.error('The specified model file "%s" does not exist!', self.__args.model)
            raise RuntimeError

        if not os.path.exists(self.get_cutspec()):
            logger.error('The specified file "%s" does not exist!', self.__args.cutspec)
            raise RuntimeError

        # Setting log level, if requested by the user
        if self.__extra_log_requested():
            log_str = self.__get_extra_log_string()
            if log_str == 'DEBUG':
                log_lvl = logging.DEBUG
            logger.setLevel(log_lvl)

        # Handle creation / reuse of specified output directory
        self.__outdir = self.__handle_output_directory()

    ########################################################################################

    def __parse_arguments(self, args: list) -> argparse.Namespace:

        r"""
            Private helper function to parse arguments using Python's argparse module
        Args:
            args: reference to the sys.argv[1:] system arguments list
        """

        self.__parser = argparse.ArgumentParser(description='Graph surgery and optimization tool for ML models.',
                                                argument_default=argparse.SUPPRESS)

        # Add positional arguments:
        self.__parser.add_argument('--model',
                                   type=str,
                                   required=True,
                                   help='path to the input model')

        self.__parser.add_argument('--cutspec',
                                   type=str,
                                   required=True,
                                   help='path to graph surgery *.json specification file')

        # Add optional arguments:
        self.__parser.add_argument('--outbase',
                                   type=str,
                                   help='path to desired base output folder')

        self.__parser.add_argument('--overwrite',
                                   action='store_true',
                                   help='forcefully overwrite content of the target directory if folder exists')

        self.__parser.add_argument('--log',
                                   type=str,
                                   choices=['DEBUG'],
                                   help='select log level: Default==INFO,WARNING,ERROR,CRITICAL (extra options: DEBUG)')

        return self.__parser.parse_args(args)

    def __handle_output_directory(self) -> str:

        r"""
            Private helper function to check existence of graph surgery output folder / create a new one / overwrite an old one
        Returns:
            string-encoded path to the final output resource folder
        """

        if not self.__outdir_explicitly_specified():
            output_directory = f'{os.path.splitext(os.path.basename(self.get_model_path()))[0]}'
        else:
            output_directory = f'{self.__args.outbase}'

        if not os.path.exists(output_directory):
            logger.critical('Creating output dir: %s', output_directory)
            os.mkdir(output_directory)
        else:

            if self.__overwrite_explicitly_specified():
                # On slower output target directories (e.g. network), folder removal could take some time.
                # Weirdly, shutil.rmtree does not seem like a blocking call, so we setup a timeout
                shutil.rmtree(output_directory)
                timeout = time.time() + 10   # 10 seconds from now
                while True:
                    if not os.path.exists(output_directory) or time.time() > timeout:
                        break
                os.mkdir(output_directory)
            else:
                valid = {'y': True, 'n': False}
                reuse = None
                logger.critical('The desired output folder "%s" is not empty!', output_directory)
                while True:
                    logger.critical('Would you like to erase its content? (y/n)')
                    choice = input().lower().strip()
                    if choice in valid:
                        reuse = valid[choice]
                        break
                    logger.critical('Please respond with "y" or "n".')
                assert reuse is not None
                if reuse:
                    logger.critical('Removing previous content of "%s"', output_directory)
                    # On slower output target directories (e.g. network), folder removal could take some time.
                    # Weirdly, shutil.rmtree does not seem like a blocking call, so we setup a timeout
                    shutil.rmtree(output_directory)
                    timeout = time.time() + 10   # 10 seconds from now
                    while True:
                        if not os.path.exists(output_directory) or time.time() > timeout:
                            break
                else:
                    logger.critical('Target output directory is not to be used.')
                    while True:
                        logger.critical('Please enter a valid absolute output path:')
                        out_abs = input().strip()
                        if not os.path.exists(out_abs):
                            output_directory = out_abs
                            break
                        logger.critical('The target folder "%s" is not empty.', out_abs)
                os.mkdir(output_directory)

        return output_directory

    def __outdir_explicitly_specified(self) -> bool:

        r"""
            Private helper to determine whether output directory was explicitly specified
        Returns:
            boolean value corresponding to the optional parser argument
        """

        return hasattr(self.__args, 'outbase')

    def __overwrite_explicitly_specified(self) -> bool:

        r"""
            Private helper to determine whether output directory overwrite was explicitly requested
        Returns:
            boolean value corresponding to the optional parser argument
        """

        return hasattr(self.__args, 'overwrite')

    def __extra_log_requested(self) -> bool:

        r"""
            Private helper to determine whether a specific logging option was explicitly requested
        Returns:
            boolean value corresponding to the optional parser argument
        """

        return hasattr(self.__args, 'log')

    def __get_extra_log_string(self) -> str:

        r"""
            Private helper to determine which extra logging option was explicitly requested
        Returns:
            string-encoded extra logging option specifier
        """

        return self.__args.log

    ########################################################################################

    def get_model_path(self) -> str:

        r"""
            Public getter function returning the path to the input model
        Returns:
            string-encoded path to the input model
        """

        return self.__args.model

    def get_cutspec(self) -> str:

        r"""
            Public getter function returning the path to the input cutspec
        Returns:
            string-encoded path to the input cutspec
        """

        return self.__args.cutspec

    def get_outdir(self) -> str:

        r"""
            Public getter function returning the path to the graph surgery output directory
        Returns:
            string-encoded path to the graph surgery output directory
        """

        return self.__outdir
