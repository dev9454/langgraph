##################################
# Author: robert.buecs@aptiv.com #
##################################

""" Static module to unify logging for all other modules within the Graph Surgery tool """

import logging
logging.basicConfig(level=logging.INFO,
                    handlers=[logging.FileHandler('graphsurgery.log'), logging.StreamHandler()])

logger = logging.getLogger("[GraphSurgery]")
